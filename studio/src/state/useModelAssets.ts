import { useEffect, useMemo, useState } from "react";
import type {
  LoadedModelData,
  StudioStatePayload,
  StudioViewAsset,
  StudioViewMode,
} from "../types/studio";
import type { StandaloneQueryConfig, StudioMcpBridge } from "../lib/mcpBridge";
import { verifyArtifact } from "./selection";
import { verifyBboxAgainstQa } from "../lib/coords";
import { disposeLoadedModel, loadModelFromBuffer } from "../lib/modelLoader";

export interface PrimaryModelSource {
  url: string;
  format: "glb" | "stl" | "3mf";
}

export function resolveActiveViewAsset(
  viewAssets: StudioViewAsset[] | null | undefined,
  activeViewAssetId: string | null | undefined
): StudioViewAsset | null {
  if (!Array.isArray(viewAssets) || viewAssets.length === 0) return null;
  if (activeViewAssetId) {
    const matched = viewAssets.find((v) => v.id === activeViewAssetId);
    if (matched) return matched;
  }
  return viewAssets[0] ?? null;
}

export function resolveModelSourceFromAsset(
  asset: Pick<StudioViewAsset, "glb_url" | "stl_url" | "model_3mf_url"> | null | undefined
): PrimaryModelSource | null {
  if (!asset) return null;
  if (asset.glb_url) return { url: asset.glb_url, format: "glb" };
  if (asset.stl_url) return { url: asset.stl_url, format: "stl" };
  if (asset.model_3mf_url) return { url: asset.model_3mf_url, format: "3mf" };
  return null;
}

export function resolvePrimaryModelSource(params: {
  queryGlbUrl: string | null | undefined;
  renderPackMode: boolean;
  previewGlbUrl: string | null | undefined;
  modelStlUrl: string | null | undefined;
  model3mfUrl: string | null | undefined;
  selectedViewAsset?: StudioViewAsset | null;
  fallbackViewAsset?: StudioViewAsset | null;
}): PrimaryModelSource | null {
  if (params.queryGlbUrl) {
    const lower = params.queryGlbUrl.toLowerCase();
    const format = lower.endsWith(".stl")
      ? "stl"
      : lower.endsWith(".3mf")
        ? "3mf"
        : "glb";
    return { url: params.queryGlbUrl, format };
  }
  if (!params.renderPackMode && params.selectedViewAsset) {
    return resolveModelSourceFromAsset(params.selectedViewAsset);
  }
  if (params.previewGlbUrl) return { url: params.previewGlbUrl, format: "glb" };
  if (params.modelStlUrl) return { url: params.modelStlUrl, format: "stl" };
  if (params.model3mfUrl) return { url: params.model3mfUrl, format: "3mf" };
  return resolveModelSourceFromAsset(params.fallbackViewAsset);
}

export interface UseModelAssetsOptions {
  bridge: StudioMcpBridge;
  queryConfig: StandaloneQueryConfig;
  payload: StudioStatePayload | null;
  viewMode: StudioViewMode;
  renderPackMode?: boolean;
  selectedViewAsset?: StudioViewAsset | null;
  onModelSourceChange?: () => void;
  onPrimaryModelLoaded?: (loaded: LoadedModelData) => void;
}

export interface UseModelAssetsResult {
  model: LoadedModelData | null;
  prevModel: LoadedModelData | null;
  modelLoading: boolean;
  modelError: string | null;
  prevModelError: string | null;
  gcodeBuffer: ArrayBuffer | null;
  gcodeLoading: boolean;
  gcodeError: string | null;
  hasPrevIteration: boolean;
  hasGcode: boolean;
}

function isAbortError(err: unknown): boolean {
  return err instanceof DOMException && err.name === "AbortError";
}

// A result belongs only to its request key. Clearing in an effect alone would expose
// the previous model, pins or G-code for the first frame after a selection change.
function useArtifact<T>(
  key: string | null,
  load: (signal: AbortSignal) => Promise<T>,
  dispose?: (value: T) => void,
) {
  const [result, setResult] = useState<{ key: string; value: T | null; error: string | null } | null>(null);
  useEffect(() => {
    setResult(null);
    if (!key) return;
    const controller = new AbortController();
    const { signal } = controller;
    let loaded: T | undefined;
    void load(signal).then((value) => {
      if (signal.aborted) {
        dispose?.(value);
        return;
      }
      loaded = value;
      setResult({ key, value, error: null });
    }).catch((err) => {
      if (!signal.aborted && !isAbortError(err)) {
        setResult({ key, value: null, error: err instanceof Error ? err.message : "Loading failed" });
      }
    });
    return () => {
      controller.abort();
      if (loaded !== undefined) dispose?.(loaded);
    };
  }, [key]);
  return result?.key === key ? result : null;
}

export function useModelAssets({
  bridge,
  queryConfig,
  payload,
  viewMode,
  renderPackMode = false,
  selectedViewAsset = null,
  onModelSourceChange,
  onPrimaryModelLoaded,
}: UseModelAssetsOptions): UseModelAssetsResult {
  const artifacts = payload?.artifacts;
  const prevUrl = artifacts?.prev_preview_glb_url;
  const plateUrl = artifacts?.plate_gcode_3mf_url;
  const plateHash = payload?.qa_slice?.plate_sha256;
  const previewHash = queryConfig.glbUrl ? null : artifacts?.preview_sha256;
  const projectId = payload?.active_project_id ?? queryConfig.project;
  const base = payload?.asset_base_url;
  const source = resolvePrimaryModelSource({
    queryGlbUrl: queryConfig.glbUrl,
    renderPackMode,
    previewGlbUrl: artifacts?.preview_glb_url,
    modelStlUrl: artifacts?.model_stl_url,
    model3mfUrl: artifacts?.model_3mf_url,
    selectedViewAsset,
  });
  const primaryKey = source && JSON.stringify([
    projectId, payload?.active_iteration, selectedViewAsset?.id, artifacts?.view_revision,
    previewHash, source.url, source.format, base,
  ]);
  const previousKey = prevUrl && viewMode === "diff" ? JSON.stringify([projectId, base, prevUrl]) : null;
  // Once inspected, retain the result (including a digest error) across mode switches.
  const plateKey = plateUrl && plateHash ? JSON.stringify([primaryKey, plateUrl, plateHash]) : null;
  const [inspected, setInspected] = useState<string | null>(null);
  useEffect(() => {
    if (viewMode === "gcode") setInspected(plateKey);
  }, [viewMode, plateKey]);
  const gcodeKey = viewMode === "gcode" || inspected === plateKey ? plateKey : null;

  const fetchBytes = async (url: string, signal: AbortSignal, digest?: string | null) => {
    const bytes = await bridge.fetchArtifactBuffer(url, projectId, base, signal);
    signal.throwIfAborted();
    if (digest) await verifyArtifact(bytes, digest);
    signal.throwIfAborted();
    return bytes;
  };
  const primary = useArtifact(primaryKey, async (signal) => {
    const bytes = await fetchBytes(source!.url, signal, previewHash);
    return loadModelFromBuffer(bytes, source!.format, source!.url, null);
  }, disposeLoadedModel);
  const previous = useArtifact(previousKey, async (signal) => {
    const bytes = await fetchBytes(prevUrl!, signal);
    return loadModelFromBuffer(bytes, "glb", prevUrl!, null);
  }, disposeLoadedModel);
  const gcode = useArtifact(gcodeKey, (signal) => fetchBytes(plateUrl!, signal, plateHash));
  const rawModel = primary?.value ?? null;
  useEffect(() => { onModelSourceChange?.(); }, [primaryKey, onModelSourceChange]);
  useEffect(() => {
    if (rawModel) onPrimaryModelLoaded?.(rawModel);
  }, [rawModel, onPrimaryModelLoaded]);

  // QA and telemetry updates do not rebuild geometry or move the camera.
  const qa = payload?.qa_geometry;
  const model = useMemo(() => {
    if (!rawModel) return null;
    const bboxWarning = verifyBboxAgainstQa(rawModel.bboxSizeCadMm, qa, rawModel.extras);
    return bboxWarning === rawModel.bboxWarning ? rawModel : { ...rawModel, bboxWarning };
  }, [rawModel, qa]);

  return {
    model,
    prevModel: previous?.value ?? null,
    modelLoading: !!primaryKey && !primary,
    modelError: primary?.error ?? null,
    prevModelError: previous?.error ?? null,
    gcodeBuffer: gcode?.value ?? null,
    gcodeLoading: !!gcodeKey && !gcode,
    gcodeError: gcode?.error ?? null,
    hasPrevIteration: !!prevUrl,
    hasGcode: !!plateUrl && !!plateHash,
  };
}
