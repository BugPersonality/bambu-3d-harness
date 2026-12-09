import type { PrintChecklistAck, StudioStatePayload } from "../../types/studio";
import { PrintSafetyGateCard } from "./PrintSafetyGateCard";
import { AmsDryingCard } from "./AmsDryingCard";

interface PreFlightTabProps {
  payload: StudioStatePayload | null;
  resolveAssetUrl: (relUrl: string | null | undefined) => string | null;
  onOpenBambuStudio: () => Promise<void>;
  onStartPrint: (checklist: PrintChecklistAck) => Promise<void>;
  onStartAmsDrying: (params: {
    temp_c: number;
    duration_h: number;
    human_pla_removed_confirmed: boolean;
    has_external_24v_adapter: boolean;
    rotate_tray: boolean;
    ams_id?: number;
  }) => Promise<void>;
  onCaptureBedSnapshot: () => Promise<void>;
}

export function PreFlightTab({
  payload,
  resolveAssetUrl,
  onOpenBambuStudio,
  onStartPrint,
  onStartAmsDrying,
  onCaptureBedSnapshot,
}: PreFlightTabProps) {
  return (
    <div className="p-3 space-y-3 text-xs" data-testid="preflight-panel">
      <PrintSafetyGateCard
        payload={payload}
        resolveAssetUrl={resolveAssetUrl}
        onOpenBambuStudio={onOpenBambuStudio}
        onStartPrint={onStartPrint}
        onCaptureBedSnapshot={onCaptureBedSnapshot}
      />
      <AmsDryingCard payload={payload} onStartAmsDrying={onStartAmsDrying} />
    </div>
  );
}
