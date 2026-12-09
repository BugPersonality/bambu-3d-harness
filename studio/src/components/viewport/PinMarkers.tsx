import { Html } from "@react-three/drei";
import type { DraftPinState, FeedbackPin } from "../../types/studio";
import { cadToThreeMm } from "../../lib/coords";

interface PinMarkersProps {
  pins: FeedbackPin[];
  draftPin: DraftPinState | null;
  nextPinNumber: number;
  onSelectPin?: (pin: FeedbackPin) => void;
  htmlPortal?: React.RefObject<HTMLElement | null>;
}

export function PinMarkers({
  pins,
  draftPin,
  nextPinNumber,
  onSelectPin,
  htmlPortal,
}: PinMarkersProps) {
  const portalProp = htmlPortal as React.RefObject<HTMLElement> | undefined;
  return (
    <group name="spatial_pin_markers">
      {pins.map((pin) => {
        const pos = cadToThreeMm(pin.cad_mm);
        const bg =
          pin.severity === "blocker"
            ? "bg-red-600 border-red-200"
            : pin.severity === "change"
              ? "bg-amber-500 border-amber-100 text-slate-950"
              : "bg-sky-500 border-sky-100 text-slate-950";
        return (
          <group key={`pin-${pin.pin_number}-${pin.cad_mm.join(",")}`} position={pos}>
            <mesh>
              <sphereGeometry args={[0.9, 14, 14]} />
              <meshBasicMaterial color={pin.severity === "blocker" ? "#EF4444" : "#F59E0B"} />
            </mesh>
            <Html position={[0, 3, 0]} center portal={portalProp}>
              <button
                type="button"
                onClick={(ev) => {
                  ev.stopPropagation();
                  onSelectPin?.(pin);
                }}
                title={`#${pin.pin_number}: ${pin.comment}`}
                className={`h-5 min-w-5 px-1 rounded-full border text-[10px] font-bold shadow-md cursor-pointer transition-transform hover:scale-110 ${bg}`}
              >
                {pin.pin_number}
              </button>
            </Html>
          </group>
        );
      })}

      {draftPin && (
        <group position={cadToThreeMm(draftPin.cad_mm)}>
          <mesh>
            <sphereGeometry args={[1.15, 16, 16]} />
            <meshBasicMaterial color="#EC4899" />
          </mesh>
          <Html
            position={[0, 3.5, 0]}
            center
            portal={portalProp}
            style={{ pointerEvents: "none" }}
          >
            <div className="h-6 min-w-6 px-1.5 rounded-full bg-pink-500 border-2 border-white text-[10px] font-bold text-white flex items-center justify-center shadow-lg animate-pulse">
              #{nextPinNumber}
            </div>
          </Html>
        </group>
      )}
    </group>
  );
}
