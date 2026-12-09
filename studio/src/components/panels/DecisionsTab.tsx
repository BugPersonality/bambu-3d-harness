import { useState } from "react";
import { Crosshair, MessageSquareReply, Sparkles } from "lucide-react";
import type {
  CameraFocusTarget,
  DecisionCard,
  HostCapabilitiesSummary,
} from "../../types/studio";

interface DecisionsTabProps {
  decisions: DecisionCard[];
  capabilities: HostCapabilitiesSummary;
  onFocusTarget: (target: CameraFocusTarget) => void;
  onOverrideDecision: (card: DecisionCard, reason: string) => Promise<void>;
}

const CATEGORY_COLORS: Record<string, string> = {
  material: "bg-emerald-500/15 text-emerald-300 border-emerald-500/30",
  tolerance: "bg-cyan-500/15 text-cyan-300 border-cyan-500/30",
  dfam: "bg-amber-500/15 text-amber-300 border-amber-500/30",
  orientation: "bg-violet-500/15 text-violet-300 border-violet-500/30",
  ams: "bg-pink-500/15 text-pink-300 border-pink-500/30",
  safety: "bg-red-500/15 text-red-300 border-red-500/30",
  geometry: "bg-sky-500/15 text-sky-300 border-sky-500/30",
};

export function DecisionsTab({
  decisions,
  capabilities,
  onFocusTarget,
  onOverrideDecision,
}: DecisionsTabProps) {
  const [overridingId, setOverridingId] = useState<string | null>(null);
  const [overrideReason, setOverrideReason] = useState("");
  const [sending, setSending] = useState(false);

  if (decisions.length === 0) {
    return (
      <div className="p-4 text-xs text-slate-400 flex flex-col items-center justify-center text-center gap-2 py-10">
        <Sparkles className="w-6 h-6 text-slate-600" />
        <p className="text-slate-300 font-medium">No Decision Cards logged yet</p>
        <p className="text-[11px] text-slate-500 max-w-xs">
          Non-trivial CAD, DfAM, tolerance, and material choices appear here as Mini-ADRs with
          camera focus links.
        </p>
      </div>
    );
  }

  return (
    <div className="p-3 space-y-2.5">
      {!capabilities.canMessage && capabilities.connected && (
        <div className="rounded-lg bg-slate-900/90 border border-slate-700/80 px-2.5 py-1.5 text-[11px] text-slate-400">
          Global sidebar mode: chat <code className="text-slate-300">[Override]</code> requires a
          conversation side pane.
        </div>
      )}

      {decisions.map((card) => {
        const focus = card.focus ?? card.camera_focus ?? null;
        const badgeStyle =
          CATEGORY_COLORS[card.category] ?? "bg-slate-800 text-slate-300 border-slate-700";
        const isSuperseded = card.status === "superseded";
        const isEditing = overridingId === card.id;

        return (
          <article
            key={card.id}
            data-testid={`decision-card-${card.id}`}
            className={`rounded-xl border p-3 transition ${
              isSuperseded
                ? "bg-slate-900/40 border-slate-800/70 opacity-65"
                : "bg-slate-900/85 border-slate-700/80 hover:border-slate-600"
            }`}
          >
            <div className="flex items-start justify-between gap-2 mb-1.5">
              <div className="flex flex-wrap items-center gap-1.5">
                <span
                  className={`rounded-md border px-1.5 py-0.5 text-[10px] font-mono uppercase ${badgeStyle}`}
                >
                  {card.category}
                </span>
                <span className="text-[10px] font-mono text-slate-500">{card.id}</span>
                {card.iteration && (
                  <span className="text-[10px] font-mono text-sky-400">{card.iteration}</span>
                )}
              </div>
              {card.status && card.status !== "active" && (
                <span className="text-[10px] uppercase font-mono text-slate-400">
                  {card.status}
                </span>
              )}
            </div>

            <h3 className="text-xs font-semibold text-slate-100 leading-snug mb-1">
              {card.title}
            </h3>
            <p className="text-[11px] text-slate-300 leading-relaxed mb-2">{card.rationale}</p>

            {card.alternatives && card.alternatives.length > 0 && (
              <div className="mb-2 rounded-lg bg-slate-950/70 border border-slate-800/80 px-2 py-1.5">
                <div className="text-[10px] uppercase tracking-wider text-slate-500 mb-0.5">
                  Alternatives rejected
                </div>
                <ul className="list-disc pl-3.5 space-y-0.5 text-[11px] text-slate-400">
                  {card.alternatives.map((alt, i) => (
                    <li key={`${card.id}-alt-${i}`}>{alt}</li>
                  ))}
                </ul>
              </div>
            )}

            <div className="flex items-center gap-2 pt-1">
              {focus && (
                <button
                  type="button"
                  onClick={() => onFocusTarget(focus)}
                  className="inline-flex items-center gap-1 rounded-md bg-sky-500/15 border border-sky-500/40 px-2 py-1 text-[11px] font-medium text-sky-200 hover:bg-sky-500/25 cursor-pointer transition"
                >
                  <Crosshair className="w-3 h-3" />
                  Focus
                </button>
              )}

              {/* Strictly gate chat Override button on host `message` capability */}
              {capabilities.canMessage && (
                <button
                  type="button"
                  onClick={() => {
                    if (isEditing) {
                      setOverridingId(null);
                      setOverrideReason("");
                    } else {
                      setOverridingId(card.id);
                      setOverrideReason("");
                    }
                  }}
                  className="inline-flex items-center gap-1 rounded-md bg-slate-800 border border-slate-700 px-2 py-1 text-[11px] font-medium text-slate-200 hover:bg-slate-700 cursor-pointer transition"
                >
                  <MessageSquareReply className="w-3 h-3" />
                  Override
                </button>
              )}
            </div>

            {isEditing && capabilities.canMessage && (
              <div className="mt-2 pt-2 border-t border-slate-800 space-y-1.5">
                <textarea
                  rows={2}
                  value={overrideReason}
                  onChange={(e) => setOverrideReason(e.target.value)}
                  placeholder={`Why override ${card.id}? (e.g., Switch to PETG-CF because part sits near laptop exhaust)`}
                  className="w-full rounded-lg bg-slate-950 border border-slate-700 px-2 py-1.5 text-xs text-slate-100 placeholder:text-slate-500 focus:outline-none focus:border-sky-500"
                />
                <div className="flex justify-end gap-1.5">
                  <button
                    type="button"
                    onClick={() => setOverridingId(null)}
                    className="px-2 py-1 text-[11px] text-slate-400 hover:text-slate-200 cursor-pointer"
                  >
                    Cancel
                  </button>
                  <button
                    type="button"
                    disabled={sending || !overrideReason.trim()}
                    onClick={async () => {
                      setSending(true);
                      try {
                        await onOverrideDecision(card, overrideReason.trim());
                        setOverridingId(null);
                        setOverrideReason("");
                      } finally {
                        setSending(false);
                      }
                    }}
                    className="rounded-md bg-sky-500 px-2.5 py-1 text-[11px] font-semibold text-slate-950 hover:bg-sky-400 disabled:opacity-50 cursor-pointer"
                  >
                    {sending ? "Sending…" : "Send Override"}
                  </button>
                </div>
              </div>
            )}
          </article>
        );
      })}
    </div>
  );
}
