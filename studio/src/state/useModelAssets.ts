import { useEffect, useMemo, useRef, useState } from "react";
import type {
  LoadedModelData,
  StudioStatePayload,
  StudioViewMode,
} from "../types/studio";
import type { StandaloneQueryConfig, StudioMcpBridge } from "../lib/mcpBridge";
import { verifyBboxAgainstQa } from "../lib/coords";
import { disposeLoadedModel, loadModelFromBuffer } from "../lib/modelLoader";

export interface UseModelAssetsOptions {
  bridge: StudioMcpBridge;
  queryConfig: StandaloneQueryConfig;
  payload: StudioStatePayload | null;
  viewMode: StudioViewMode;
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

  const primaryModelSource = useMemo<{
    url: string;
    format: "glb" | "stl" | "3mf";
  } | null>(() => {
    if (queryConfig.glbUrl) {
      const lower = queryConfig.glbUrl.toLowerCase();
      const format = lower.endsWith(".stl")
        ? "stl"
        : lower.endsWith(".3mf")
          ? "3mf"
          : "glb";
      return { url: queryConfig.glbUrl, format };
    }
    if (previewGlbUrl) return { url: previewGlbUrl, format: "glb" };
    if (modelStlUrl) return { url: modelStlUrl, format: "stl" };
    if (model3mfUrl) return { url: model3mfUrl, format: "3mf" };
    return null;
  }, [queryConfig.glbUrl, previewGlbUrl, modelStlUrl, model3mfUrl]);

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

  // Purely derive bbox QA warning from `payload.qa_geometry` without re-fetching or rebuilding BVH
  const qaGeometry = payload?.qa_geometry ?? null;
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
