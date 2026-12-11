import { PanelRightClose, PanelRightOpen } from "lucide-react";
import { StudioProvider, useStudio } from "./state/StudioContext";
import { StudioViewport } from "./components/viewport/StudioViewport";
import { DiffViewport } from "./components/viewport/DiffViewport";
import { GcodeScrubber } from "./components/viewport/GcodeScrubber";
import { TopHeader } from "./components/panels/TopHeader";
import { ViewportToolbar } from "./components/panels/ViewportToolbar";
import { ViewportHud } from "./components/ViewportHud";
import { InspectorDrawer } from "./components/InspectorDrawer";

function StudioShell() {
  const {
    renderPackMode,
    payload,
    model,
    modelLoading,
    gcodeBuffer,
    gcodeLoading,
    gcodeError,
    viewport,
    dispatch,
    htmlPortalRef,
  } = useStudio();

  const { viewMode, darkViewport, inspectorOpen } = viewport;

  // Full-bleed Render Pack mode for Playwright (`render_pack.py`)
  if (renderPackMode) {
    return (
      <div className="w-screen h-screen overflow-hidden bg-[#0F1117]">
        <StudioViewport />
      </div>
    );
  }

  return (
    <div className="w-screen h-screen flex flex-col overflow-hidden bg-[#0B0D12] text-slate-100">
      <TopHeader />

      <main className="flex-1 min-h-0 flex relative overflow-hidden">
        {/* Main 3D / Diff / G-Code Viewport Area (only active WebGL canvas mounted) */}
        <div className="flex-1 min-w-0 relative overflow-hidden">
          {/* Persistent portal host for Drei <Html> overlays so Canvas view-switches never race DOM teardown */}
          <div
            ref={htmlPortalRef}
            className="pointer-events-none absolute inset-0 z-10 overflow-hidden"
          />

          {viewMode === "inspect" && <StudioViewport />}
          {viewMode === "diff" && <DiffViewport />}
          {viewMode === "gcode" && (
            <GcodeScrubber
              key={payload?.qa_slice?.plate_sha256}
              gcodeBuffer={gcodeBuffer}
              loading={gcodeLoading}
              error={gcodeError}
              darkViewport={darkViewport}
              calibration={payload?.calibration ?? null}
            />
          )}

          <ViewportHud />

          {/* Inspector Drawer Toggle Button */}
          <button
            type="button"
            onClick={() => dispatch({ type: "TOGGLE_INSPECTOR_OPEN" })}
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
                  No preview loaded
                </div>
                <p className="text-xs text-slate-400">
                  Select a project iteration with <code>preview.glb</code>,{" "}
                  <code>model.stl</code>, or <code>model.3mf</code> to inspect geometry on the
                  virtual Bambu Lab P2S plate.
                </p>
              </div>
            </div>
          )}

          <ViewportToolbar />
        </div>

        <InspectorDrawer />
      </main>
    </div>
  );
}

export default function App() {
  return (
    <StudioProvider>
      <StudioShell />
    </StudioProvider>
  );
}
