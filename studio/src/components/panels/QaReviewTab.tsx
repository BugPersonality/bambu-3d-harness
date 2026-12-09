import { useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Crosshair,
  Image as ImageIcon,
  ShieldAlert,
  Sparkles,
  XCircle,
} from "lucide-react";
import type {
  CameraFocusTarget,
  CriticReviewRecord,
  GeometryQAReport,
  SlicerQAReport,
  StudioStatePayload,
} from "../../types/studio";
import {
  formatDuration,
  OVERHANG_HIGH_RISK_AREA_MM2,
  OVERHANG_WARN_AREA_MM2,
  resolveSafeAmsEnvelopeMm,
} from "../../lib/coords";

interface QaReviewTabProps {
  payload: StudioStatePayload | null;
  qaGeometry: GeometryQAReport | null;
  qaSlice: SlicerQAReport | null;
  review: CriticReviewRecord | null;
  resolveAssetUrl: (relUrl: string) => string | null;
  onFocusTarget: (target: CameraFocusTarget) => void;
  onSelectConcept: (conceptId: string) => Promise<void>;
}

function StatusBadge({ status }: { status: string }) {
  const s = status.toUpperCase();
  const cls =
    s === "PASS"
      ? "bg-emerald-500/15 text-emerald-300 border-emerald-500/40"
      : s === "WARN" || s === "CONCERNS" || s === "SLICER_UNAVAILABLE"
        ? "bg-amber-500/15 text-amber-300 border-amber-500/40"
        : "bg-red-500/15 text-red-300 border-red-500/40";
  return (
    <span className={`rounded-md border px-1.5 py-0.5 text-[10px] font-mono font-semibold ${cls}`}>
      {s}
    </span>
  );
}

export function QaReviewTab({
  payload,
  qaGeometry,
  qaSlice,
  review,
  resolveAssetUrl,
  onFocusTarget,
  onSelectConcept,
}: QaReviewTabProps) {
  const [lightboxUrl, setLightboxUrl] = useState<string | null>(null);
  const [selectingConcept, setSelectingConcept] = useState<string | null>(null);

  const renders = payload?.artifacts?.renders ?? [];
  const safeAmsEnv = resolveSafeAmsEnvelopeMm(payload?.calibration);
  const safeAmsLabel =
    safeAmsEnv[0] === safeAmsEnv[1] ? `${safeAmsEnv[0]}² AMS` : `${safeAmsEnv[0]}×${safeAmsEnv[1]} AMS`;
  const rawConcepts = (payload?.state?.metadata?.concepts ?? null) as
    | Array<{ concept_id: string; title?: string; label?: string; image_url?: string }>
    | null;

  return (
    <div className="p-3 space-y-3 text-xs">
      {/* Tier 1: Geometry QA */}
      <section className="rounded-xl bg-slate-900/85 border border-slate-700/80 p-3 space-y-2">
        <div className="flex items-center justify-between">
          <h3 className="font-semibold text-slate-100">Tier 1 · Geometry QA</h3>
          {qaGeometry ? (
            <StatusBadge status={qaGeometry.status} />
          ) : (
            <span className="text-[11px] text-slate-500">Not run</span>
          )}
        </div>

        {qaGeometry && (
          <>
            <div className="grid grid-cols-2 gap-1.5 text-[11px] font-mono">
              <div className="rounded-lg bg-slate-950/70 p-2 border border-slate-800">
                <div className="text-[10px] text-slate-500">BBox (CAD mm)</div>
                <div className="text-slate-200">
                  {qaGeometry.bbox_mm.map((v) => v.toFixed(1)).join(" × ")}
                </div>
              </div>
              <div className="rounded-lg bg-slate-950/70 p-2 border border-slate-800">
                <div className="text-[10px] text-slate-500">Volume / Tris</div>
                <div className="text-slate-200">
                  {qaGeometry.volume_cm3.toFixed(1)} cm³ · {qaGeometry.triangle_count.toLocaleString()}
                </div>
              </div>
              {qaGeometry.walls && (
                <div className="rounded-lg bg-slate-950/70 p-2 border border-slate-800">
                  <div className="text-[10px] text-slate-500">Min Wall</div>
                  <div
                    className={
                      qaGeometry.walls.hard_fail_count > 0
                        ? "text-red-400"
                        : qaGeometry.walls.warn_count > 0
                          ? "text-amber-300"
                          : "text-emerald-300"
                    }
                  >
                    {qaGeometry.walls.min_detected_mm != null
                      ? `${qaGeometry.walls.min_detected_mm.toFixed(2)} mm`
                      : "OK"}{" "}
                    <span className="text-slate-500">(≥{qaGeometry.walls.target_mm})</span>
                  </div>
                </div>
              )}
              {qaGeometry.overhangs && (
                <div className="rounded-lg bg-slate-950/70 p-2 border border-slate-800">
                  <div className="text-[10px] text-slate-500">Max Overhang</div>
                  <div
                    className={
                      qaGeometry.overhangs.high_risk_area_mm2 > OVERHANG_HIGH_RISK_AREA_MM2
                        ? "text-red-400"
                        : qaGeometry.overhangs.warn_area_mm2 > OVERHANG_WARN_AREA_MM2
                          ? "text-amber-300"
                          : "text-emerald-300"
                    }
                  >
                    {qaGeometry.overhangs.max_overhang_angle_deg.toFixed(1)}°{" "}
                    <span className="text-slate-500">
                      (≤{qaGeometry.overhangs.safe_angle_deg}°)
                    </span>
                  </div>
                </div>
              )}
            </div>

            {/* Key physics checks */}
            <div className="flex flex-wrap gap-1.5 text-[10px] font-mono">
              <span
                className={`inline-flex items-center gap-1 rounded px-1.5 py-0.5 border ${
                  qaGeometry.is_watertight && qaGeometry.is_manifold
                    ? "bg-emerald-500/10 border-emerald-500/30 text-emerald-300"
                    : "bg-red-500/10 border-red-500/30 text-red-300"
                }`}
              >
                {qaGeometry.is_watertight && qaGeometry.is_manifold ? (
                  <CheckCircle2 className="w-3 h-3" />
                ) : (
                  <XCircle className="w-3 h-3" />
                )}
                Watertight
              </span>
              <span
                className={`inline-flex items-center gap-1 rounded px-1.5 py-0.5 border ${
                  !qaGeometry.exceeds_safe_ams_envelope
                    ? "bg-emerald-500/10 border-emerald-500/30 text-emerald-300"
                    : "bg-amber-500/10 border-amber-500/30 text-amber-300"
                }`}
              >
                {!qaGeometry.exceeds_safe_ams_envelope
                  ? `Fits ${safeAmsLabel}`
                  : `Exceeds ${safeAmsLabel}`}
              </span>
              {qaGeometry.intersects_cutter_zone && (
                <span className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 border bg-red-500/15 border-red-500/40 text-red-300">
                  <ShieldAlert className="w-3 h-3" />
                  Cutter Zone!
                </span>
              )}
              {qaGeometry.stability?.auto_brim_recommended && (
                <span className="rounded px-1.5 py-0.5 border bg-amber-500/15 border-amber-500/40 text-amber-300">
                  Auto-Brim Rec.
                </span>
              )}
            </div>

            {qaGeometry.findings && qaGeometry.findings.length > 0 && (
              <div className="space-y-1 pt-1">
                {qaGeometry.findings.map((f, idx) => (
                  <div
                    key={`${f.code}-${idx}`}
                    className="flex items-start justify-between gap-2 rounded-lg bg-slate-950/70 border border-slate-800 px-2 py-1.5 text-[11px]"
                  >
                    <div>
                      <span
                        className={`font-mono text-[10px] mr-1.5 uppercase ${
                          f.severity === "fail" || f.severity === "critical"
                            ? "text-red-400"
                            : f.severity === "warn"
                              ? "text-amber-300"
                              : "text-sky-300"
                        }`}
                      >
                        [{f.severity}]
                      </span>
                      <span className="text-slate-200">{f.message}</span>
                    </div>
                    {f.location_cad_mm && (
                      <button
                        type="button"
                        onClick={() =>
                          onFocusTarget({
                            position_cad_mm: [
                              f.location_cad_mm![0] + 45,
                              f.location_cad_mm![1] - 45,
                              f.location_cad_mm![2] + 35,
                            ],
                            target_cad_mm: f.location_cad_mm,
                            overlay: f.code.toLowerCase().includes("overhang") ? "overhang" : "none",
                            brep_face_index: null,
                          })
                        }
                        className="shrink-0 inline-flex items-center gap-0.5 text-[10px] text-sky-300 hover:text-sky-200 cursor-pointer"
                      >
                        <Crosshair className="w-3 h-3" />
                        Focus
                      </button>
                    )}
                  </div>
                ))}
              </div>
            )}
          </>
        )}
      </section>

      {/* Tier 2: Slicer QA */}
      <section className="rounded-xl bg-slate-900/85 border border-slate-700/80 p-3 space-y-2">
        <div className="flex items-center justify-between">
          <h3 className="font-semibold text-slate-100">Tier 2 · Slicer QA</h3>
          {qaSlice ? (
            <StatusBadge status={qaSlice.status} />
          ) : (
            <span className="text-[11px] text-slate-500">Not sliced</span>
          )}
        </div>
        {qaSlice && qaSlice.status === "slicer_unavailable" && (
          <div className="rounded-lg bg-amber-950/40 border border-amber-500/30 px-2.5 py-2 text-[11px] text-amber-200 flex items-start gap-2">
            <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5 text-amber-400" />
            <span>
              {qaSlice.message ||
                "Bambu Studio CLI not installed locally — Phase 0 offline geometry QA mode."}
            </span>
          </div>
        )}
        {qaSlice && qaSlice.status !== "slicer_unavailable" && (
          <div className="grid grid-cols-3 gap-1.5 font-mono text-[11px]">
            <div className="rounded-lg bg-slate-950/70 p-2 border border-slate-800">
              <div className="text-[10px] text-slate-500">Time</div>
              <div className="text-slate-100">{formatDuration(qaSlice.estimated_time_s)}</div>
            </div>
            <div className="rounded-lg bg-slate-950/70 p-2 border border-slate-800">
              <div className="text-[10px] text-slate-500">Mass</div>
              <div className="text-slate-100">{qaSlice.total_weight_g.toFixed(1)} g</div>
            </div>
            <div className="rounded-lg bg-slate-950/70 p-2 border border-slate-800">
              <div className="text-[10px] text-slate-500">Flush</div>
              <div className={qaSlice.flush_warning ? "text-amber-300" : "text-emerald-300"}>
                {(qaSlice.flush_ratio * 100).toFixed(1)}%
              </div>
            </div>
          </div>
        )}
      </section>

      {/* Tier 3: Independent Critic Review */}
      <section className="rounded-xl bg-slate-900/85 border border-slate-700/80 p-3 space-y-2">
        <div className="flex items-center justify-between">
          <h3 className="font-semibold text-slate-100">Tier 3 · VLM Critic</h3>
          {review ? (
            <StatusBadge status={review.verdict} />
          ) : (
            <span className="text-[11px] text-slate-500">Pending</span>
          )}
        </div>
        {review && (
          <>
            <p className="text-[11px] text-slate-300 leading-relaxed">{review.summary}</p>
            {review.vqa_checks && review.vqa_checks.length > 0 && (
              <div className="space-y-1">
                {review.vqa_checks.map((chk, idx) => (
                  <div
                    key={`vqa-${idx}`}
                    className="rounded-lg bg-slate-950/70 border border-slate-800 px-2 py-1.5 text-[11px]"
                  >
                    <div className="flex items-center justify-between gap-2 mb-0.5">
                      <span className="font-medium text-slate-200">{chk.question}</span>
                      <StatusBadge status={chk.status} />
                    </div>
                    <div className="text-[10px] text-slate-400">
                      Observed: {chk.observed}
                    </div>
                  </div>
                ))}
              </div>
            )}
          </>
        )}
      </section>

      {/* Diagnostic Render Pack Gallery */}
      {renders.length > 0 && (
        <section className="rounded-xl bg-slate-900/85 border border-slate-700/80 p-3 space-y-2">
          <div className="flex items-center gap-1.5 font-semibold text-slate-100">
            <ImageIcon className="w-3.5 h-3.5 text-sky-400" />
            <span>Diagnostic Renders ({renders.length})</span>
          </div>
          <div className="grid grid-cols-2 gap-2">
            {renders.map((r) => {
              const imgUrl = resolveAssetUrl(r.url);
              if (!imgUrl) return null;
              return (
                <button
                  key={r.name}
                  type="button"
                  onClick={() => setLightboxUrl(imgUrl)}
                  className="group rounded-lg overflow-hidden border border-slate-800 bg-slate-950 hover:border-sky-500/60 transition text-left cursor-pointer"
                >
                  <img
                    src={imgUrl}
                    alt={r.name}
                    className="w-full h-24 object-cover group-hover:scale-105 transition-transform"
                  />
                  <div className="px-1.5 py-1 text-[10px] font-mono text-slate-400 truncate">
                    {r.name}
                  </div>
                </button>
              );
            })}
          </div>
        </section>
      )}

      {/* Concept Picker (when T2 Studio concepts exist) */}
      {rawConcepts && rawConcepts.length > 0 && (
        <section className="rounded-xl bg-slate-900/85 border border-slate-700/80 p-3 space-y-2">
          <div className="flex items-center gap-1.5 font-semibold text-slate-100">
            <Sparkles className="w-3.5 h-3.5 text-violet-400" />
            <span>Concept Picker</span>
          </div>
          <div className="grid grid-cols-2 gap-2">
            {rawConcepts.map((c) => {
              const isSelected = payload?.state?.selected_concept_id === c.concept_id;
              return (
                <div
                  key={c.concept_id}
                  className={`rounded-lg border p-2 ${
                    isSelected
                      ? "bg-violet-500/15 border-violet-400"
                      : "bg-slate-950/70 border-slate-800"
                  }`}
                >
                  <div className="text-[11px] font-semibold text-slate-100 mb-1">
                    {c.label || c.title || c.concept_id}
                  </div>
                  <button
                    type="button"
                    disabled={selectingConcept === c.concept_id}
                    onClick={async () => {
                      setSelectingConcept(c.concept_id);
                      try {
                        await onSelectConcept(c.concept_id);
                      } finally {
                        setSelectingConcept(null);
                      }
                    }}
                    className="w-full rounded bg-violet-500/25 hover:bg-violet-500/35 border border-violet-400/50 py-1 text-[10px] font-medium text-violet-200 cursor-pointer"
                  >
                    {isSelected ? "Selected ✓" : "Pick Winner"}
                  </button>
                </div>
              );
            })}
          </div>
        </section>
      )}

      {/* Lightbox Modal for Render Sheets */}
      {lightboxUrl && (
        <div
          className="fixed inset-0 z-50 bg-black/85 flex items-center justify-center p-6"
          onClick={() => setLightboxUrl(null)}
        >
          <img
            src={lightboxUrl}
            alt="Diagnostic render sheet"
            className="max-w-full max-h-full rounded-lg border border-slate-700 shadow-2xl"
          />
        </div>
      )}
    </div>
  );
}
