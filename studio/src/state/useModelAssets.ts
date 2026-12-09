import { useEffect, useMemo, useRef, useState } from "react";
import type {
  LoadedModelData,
  StudioStatePayload,
  StudioViewAsset,
  StudioViewMode,
} from "../types/studio";
import type { StandaloneQueryConfig, StudioMcpBridge } from "../lib/mcpBridge";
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
    const fromSelected = resolveModelSourceFromAsset(params.selectedViewAsset);
    if (fromSelected) return fromSelected;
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
  const [rawModel, setRawModel] = useState<LoadedModelData | null>(null);
  const [prevModel, setPrevModel] = useState<LoadedModelData | null>(null);
  const [modelLoading, setModelLoading] = useState(false);
  const [modelError, setModelError] = useState<string | null>(null);
  const [prevModelError, setPrevModelError] = useState<string | null>(null);

  const [gcodeBuffer, setGcodeBuffer] = useState<ArrayBuffer | null>(null);
  const [gcodeLoading, setGcodeLoading] = useState(false);
  const [gcodeError, setGcodeError] = useState<string | null>(null);

  const rawModelRef = useRef<LoadedModelData | null>(null);
  const prevModelRef = useRef<LoadedModelData | null>(null);
  rawModelRef.current = rawModel;
  prevModelRef.current = prevModel;

  const loadedPrevUrlRef = useRef<string | null>(null);
  const loadedGcodeUrlRef = useRef<string | null>(null);

  const onModelSourceChangeRef = useRef(onModelSourceChange);
  const onPrimaryModelLoadedRef = useRef(onPrimaryModelLoaded);
  onModelSourceChangeRef.current = onModelSourceChange;
  onPrimaryModelLoadedRef.current = onPrimaryModelLoaded;

  // Dispose GPU geometries & BVH trees on unmount
  useEffect(() => {
    return () => {
      disposeLoadedModel(rawModelRef.current);
      disposeLoadedModel(prevModelRef.current);
      rawModelRef.current = null;
      prevModelRef.current = null;
    };
  }, []);

  // Key strictly on primitive artifact URLs (NOT `payload` or `payload.qa_geometry` references!)
  const previewGlbUrl = payload?.artifacts?.preview_glb_url ?? null;
  const modelStlUrl = payload?.artifacts?.model_stl_url ?? null;
  const model3mfUrl = payload?.artifacts?.model_3mf_url ?? null;
  const prevGlbUrl = payload?.artifacts?.prev_preview_glb_url ?? null;
  const plateGcodeUrl = payload?.artifacts?.plate_gcode_3mf_url ?? null;
  const activeProjectId = payload?.active_project_id ?? queryConfig.project;
  const assetBaseUrl = payload?.asset_base_url;

  const selectedAssetGlb = selectedViewAsset?.glb_url ?? null;
  const selectedAssetStl = selectedViewAsset?.stl_url ?? null;
  const selectedAsset3mf = selectedViewAsset?.model_3mf_url ?? null;
  const firstViewAsset = payload?.artifacts?.view_assets?.[0] ?? null;
  const firstAssetGlb = firstViewAsset?.glb_url ?? null;
  const firstAssetStl = firstViewAsset?.stl_url ?? null;
  const firstAsset3mf = firstViewAsset?.model_3mf_url ?? null;

  const primaryModelSource = useMemo<PrimaryModelSource | null>(
    () =>
      resolvePrimaryModelSource({
        queryGlbUrl: queryConfig.glbUrl,
        renderPackMode,
        previewGlbUrl,
        modelStlUrl,
        model3mfUrl,
        selectedViewAsset:
          selectedAssetGlb || selectedAssetStl || selectedAsset3mf
            ? {
                id: selectedViewAsset?.id ?? "selected",
                label: selectedViewAsset?.label ?? "Selected",
                kind: selectedViewAsset?.kind ?? "plate",
                glb_url: selectedAssetGlb,
                stl_url: selectedAssetStl,
                model_3mf_url: selectedAsset3mf,
              }
            : null,
        fallbackViewAsset:
          firstAssetGlb || firstAssetStl || firstAsset3mf
            ? {
                id: firstViewAsset?.id ?? "default",
                label: firstViewAsset?.label ?? "Default",
                kind: firstViewAsset?.kind ?? "default",
                glb_url: firstAssetGlb,
                stl_url: firstAssetStl,
                model_3mf_url: firstAsset3mf,
              }
            : null,
      }),
    [
      queryConfig.glbUrl,
      renderPackMode,
      previewGlbUrl,
      modelStlUrl,
      model3mfUrl,
      selectedAssetGlb,
      selectedAssetStl,
      selectedAsset3mf,
      selectedViewAsset?.id,
      selectedViewAsset?.label,
      selectedViewAsset?.kind,
      firstAssetGlb,
      firstAssetStl,
      firstAsset3mf,
      firstViewAsset?.id,
      firstViewAsset?.label,
      firstViewAsset?.kind,
    ]
  );

  // Load primary 3D model strictly when URL/format/project/baseUrl changes — never on qa_geometry refresh!
  useEffect(() => {
    let cancelled = false;
    const controller = new AbortController();

    if (!primaryModelSource) {
      setRawModel((prev) => {
        disposeLoadedModel(prev);
        return null;
      });
      setModelError(null);
      setModelLoading(false);
      return;
    }

    setModelLoading(true);
    setModelError(null);
    onModelSourceChangeRef.current?.();

    void (async () => {
      try {
        const buffer = await bridge.fetchArtifactBuffer(
          primaryModelSource.url,
          activeProjectId,
          assetBaseUrl,
          controller.signal
        );
        const loaded = await loadModelFromBuffer(
          buffer,
          primaryModelSource.format,
          primaryModelSource.url,
          null
        );
        if (cancelled) {
          disposeLoadedModel(loaded);
          return;
        }
        setRawModel((prev) => {
          disposeLoadedModel(prev);
          return loaded;
        });
        onPrimaryModelLoadedRef.current?.(loaded);
      } catch (err) {
        if (!cancelled && !isAbortError(err)) {
          setRawModel((prev) => {
            disposeLoadedModel(prev);
            return null;
          });
          setModelError(err instanceof Error ? err.message : "Failed to load 3D model");
        }
      } finally {
        if (!cancelled) {
          setModelLoading(false);
        }
      }
    })();

    return () => {
      cancelled = true;
      controller.abort();
    };
  }, [
    primaryModelSource?.url,
    primaryModelSource?.format,
    activeProjectId,
    assetBaseUrl,
    bridge,
  ]);

  // Purely derive bbox QA warning from `payload.qa_geometry` without re-fetching or rebuilding BVH.
  // Skip root qa_geometry bbox comparison when inspecting an individual sub-plate view.
  const qaGeometry =
    !renderPackMode && selectedViewAsset?.kind === "plate"
      ? null
      : (payload?.qa_geometry ?? null);
  const model = useMemo<LoadedModelData | null>(() => {
    if (!rawModel) return null;
    const bboxWarning = verifyBboxAgainstQa(
      rawModel.bboxSizeCadMm,
      qaGeometry,
      rawModel.extras
    );
    if (bboxWarning === rawModel.bboxWarning) {
      return rawModel;
    }
    return { ...rawModel, bboxWarning };
  }, [rawModel, qaGeometry]);

  // Lazy-load previous iteration model for synchronized Diff view (always clear stale prevModel when absent)
  useEffect(() => {
    if (!prevGlbUrl) {
      loadedPrevUrlRef.current = null;
      setPrevModel((prev) => {
        disposeLoadedModel(prev);
        return null;
      });
      setPrevModelError(null);
      return;
    }
    if (viewMode !== "diff") return;
    if (loadedPrevUrlRef.current === prevGlbUrl && prevModelRef.current) return;

    let cancelled = false;
    const controller = new AbortController();
    setPrevModelError(null);

    void (async () => {
      try {
        const buf = await bridge.fetchArtifactBuffer(
          prevGlbUrl,
          activeProjectId,
          assetBaseUrl,
          controller.signal
        );
        const loaded = await loadModelFromBuffer(buf, "glb", prevGlbUrl, null);
        if (cancelled) {
          disposeLoadedModel(loaded);
          return;
        }
        loadedPrevUrlRef.current = prevGlbUrl;
        setPrevModelError(null);
        setPrevModel((prev) => {
          disposeLoadedModel(prev);
          return loaded;
        });
      } catch (err) {
        if (!cancelled && !isAbortError(err)) {
          loadedPrevUrlRef.current = null;
          setPrevModel((prev) => {
            disposeLoadedModel(prev);
            return null;
          });
          setPrevModelError(
            err instanceof Error ? err.message : "Failed to load previous iteration model"
          );
        }
      }
    })();

    return () => {
      cancelled = true;
      controller.abort();
    };
  }, [viewMode, prevGlbUrl, activeProjectId, assetBaseUrl, bridge]);

  // Lazy-load sliced .gcode.3mf when G-code scrubber mode is opened
  useEffect(() => {
    if (!plateGcodeUrl) {
      loadedGcodeUrlRef.current = null;
      setGcodeBuffer(null);
      setGcodeError(null);
      return;
    }
    if (viewMode !== "gcode") return;
    if (loadedGcodeUrlRef.current === plateGcodeUrl) return;

    let cancelled = false;
    const controller = new AbortController();
    setGcodeLoading(true);
    setGcodeError(null);

    void (async () => {
      try {
        const buf = await bridge.fetchArtifactBuffer(
          plateGcodeUrl,
          activeProjectId,
          assetBaseUrl,
          controller.signal
        );
        if (!cancelled) {
          loadedGcodeUrlRef.current = plateGcodeUrl;
          setGcodeBuffer(buf);
        }
      } catch (err) {
        if (!cancelled && !isAbortError(err)) {
          loadedGcodeUrlRef.current = null;
          setGcodeBuffer(null);
          setGcodeError(err instanceof Error ? err.message : "Failed to fetch plate.gcode.3mf");
        }
      } finally {
        if (!cancelled) {
          setGcodeLoading(false);
        }
      }
    })();

    return () => {
      cancelled = true;
      controller.abort();
    };
  }, [viewMode, plateGcodeUrl, activeProjectId, assetBaseUrl, bridge]);

  return {
    model,
    prevModel,
    modelLoading,
    modelError,
    prevModelError,
    gcodeBuffer,
    gcodeLoading,
    gcodeError,
    hasPrevIteration: Boolean(prevGlbUrl),
    hasGcode: Boolean(plateGcodeUrl),
  };
}
