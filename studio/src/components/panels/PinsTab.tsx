import { useState } from "react";
import { Crosshair, MapPin, Send, Save, Trash2 } from "lucide-react";
import type {
  DraftPinState,
  FeedbackPin,
  HostCapabilitiesSummary,
} from "../../types/studio";

interface PinsTabProps {
  pins: FeedbackPin[];
  draftPin: DraftPinState | null;
  label: string;
  capabilities: HostCapabilitiesSummary;
  onDiscardDraft: () => void;
  onSaveDraft: (
    comment: string,
    severity: "note" | "change" | "blocker",
    sendToChat: boolean
  ) => Promise<boolean>;
  onFocusPin: (pin: FeedbackPin) => void;
}

export function PinsTab({
  pins,
  draftPin,
  label,
  capabilities,
  onDiscardDraft,
  onSaveDraft,
  onFocusPin,
}: PinsTabProps) {
  const [comment, setComment] = useState("");
  const [severity, setSeverity] = useState<"note" | "change" | "blocker">("change");
  const [saving, setSaving] = useState(false);

  const handleSubmit = async (sendToChat: boolean) => {
    if (!comment.trim()) return;
    setSaving(true);
    try {
      if (!await onSaveDraft(comment.trim(), severity, sendToChat)) return;
      setComment("");
      setSeverity("change");
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="p-3 space-y-3 text-xs">
      <h3 className="font-medium text-slate-200">{label}</h3>
      <div className="rounded-lg bg-slate-900/70 border border-slate-800 px-2.5 py-2 text-[11px] text-slate-400">
        <strong className="text-slate-200">Shift + Click</strong> any surface on the 3D model (or
        enable <strong className="text-pink-300">Pin</strong> mode) to capture exact CAD mm
        coordinates, normal, B-Rep face index, and a viewport PNG snapshot.
      </div>

      {/* Active Draft Pin Composer */}
      {draftPin && (
        <div className="rounded-xl bg-pink-950/30 border border-pink-500/50 p-3 space-y-2.5">
          <div className="flex items-center justify-between">
            <div className="inline-flex items-center gap-1.5 font-semibold text-pink-200">
              <MapPin className="w-3.5 h-3.5 text-pink-400" />
              <span>New pin</span>
            </div>
            <button
              type="button"
              onClick={onDiscardDraft}
              className="text-slate-400 hover:text-red-300 cursor-pointer"
              title="Discard pin"
            >
              <Trash2 className="w-3.5 h-3.5" />
            </button>
          </div>

          <div className="grid grid-cols-2 gap-1.5 font-mono text-[10px] text-slate-300 bg-slate-950/70 rounded-lg p-2 border border-slate-800">
            <div>
              <span className="text-slate-500">CAD mm:</span>{" "}
              [{draftPin.cad_mm.map((v) => v.toFixed(1)).join(", ")}]
            </div>
            <div>
              <span className="text-slate-500">Normal:</span>{" "}
              [{draftPin.normal_cad.map((v) => v.toFixed(2)).join(", ")}]
            </div>
            <div className="col-span-2">
              <span className="text-slate-500">B-Rep Face:</span>{" "}
              {draftPin.brep_face_index != null ? `#${draftPin.brep_face_index}` : "Mesh surface"}
            </div>
          </div>

          {draftPin.screenshot_png_b64 && (
            <img
              src={`data:image/png;base64,${draftPin.screenshot_png_b64}`}
              alt="Captured viewport snapshot"
              className="w-full h-28 object-cover rounded-lg border border-slate-700"
            />
          )}

          <div className="flex items-center gap-1.5">
            {(["note", "change", "blocker"] as const).map((sev) => (
              <button
                key={sev}
                type="button"
                onClick={() => setSeverity(sev)}
                className={`flex-1 rounded-md py-1 text-[10px] font-mono uppercase border cursor-pointer ${
                  severity === sev
                    ? sev === "blocker"
                      ? "bg-red-500/25 border-red-400 text-red-200"
                      : sev === "change"
                        ? "bg-amber-500/25 border-amber-400 text-amber-200"
                        : "bg-sky-500/25 border-sky-400 text-sky-200"
                    : "bg-slate-900 border-slate-800 text-slate-400"
                }`}
              >
                {sev}
              </button>
            ))}
          </div>

          <textarea
            rows={2}
            value={comment}
            onChange={(e) => setComment(e.target.value)}
            placeholder="Describe the CAD change (e.g., Add 3 mm fillet along this upper edge)…"
            className="w-full rounded-lg bg-slate-950 border border-slate-700 px-2.5 py-1.5 text-xs text-slate-100 placeholder:text-slate-500 focus:outline-none focus:border-pink-400"
          />

          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={saving || !comment.trim()}
              onClick={() => handleSubmit(false)}
              className="flex-1 inline-flex items-center justify-center gap-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-600 py-1.5 text-[11px] font-medium text-slate-100 disabled:opacity-50 cursor-pointer"
            >
              <Save className="w-3.5 h-3.5" />
              Save Pin
            </button>

            {capabilities.canMessage && (
              <button
                type="button"
                disabled={saving || !comment.trim()}
                onClick={() => handleSubmit(true)}
                className="flex-1 inline-flex items-center justify-center gap-1.5 rounded-lg bg-pink-500 hover:bg-pink-400 py-1.5 text-[11px] font-semibold text-slate-950 disabled:opacity-50 cursor-pointer"
              >
                <Send className="w-3.5 h-3.5" />
                Save & Chat
              </button>
            )}
          </div>
        </div>
      )}

      {/* Saved Spatial Pins */}
      {pins.length === 0 && !draftPin ? (
        <div className="py-8 text-center text-slate-500 text-[11px]">
          No spatial feedback pins on this view yet.
        </div>
      ) : (
        <div className="space-y-2">
          {pins.map((pin) => (
            <div
              key={`saved-pin-${pin.pin_number}-${pin.cad_mm.join(",")}`}
              className="rounded-xl bg-slate-900/85 border border-slate-700/80 p-2.5 space-y-1.5"
            >
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-1.5">
                  <span className="inline-flex h-5 w-5 items-center justify-center rounded-full bg-amber-500 text-[10px] font-bold text-slate-950">
                    {pin.pin_number}
                  </span>
                  <span className="text-[10px] font-mono uppercase text-slate-400">
                    {pin.severity}
                  </span>
                  {pin.brep_face_index != null && (
                    <span className="text-[10px] font-mono text-sky-400">
                      Face #{pin.brep_face_index}
                    </span>
                  )}
                </div>
                <button
                  type="button"
                  onClick={() => onFocusPin(pin)}
                  className="inline-flex items-center gap-1 text-[10px] text-sky-300 hover:text-sky-200 cursor-pointer"
                >
                  <Crosshair className="w-3 h-3" />
                  Focus
                </button>
              </div>
              <p className="text-[11px] text-slate-200 leading-relaxed">{pin.comment}</p>
              <div className="text-[10px] font-mono text-slate-500">
                CAD [{pin.cad_mm.map((v) => v.toFixed(1)).join(", ")}] mm
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
