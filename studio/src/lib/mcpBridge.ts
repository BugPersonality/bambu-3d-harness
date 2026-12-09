import {
  App,
  applyDocumentTheme,
  applyHostStyleVariables,
  type McpUiHostContext,
} from "@modelcontextprotocol/ext-apps";
import type {
  FeedbackPin,
  HostCapabilitiesSummary,
  PrintChecklistAck,
  RenderPackView,
  StudioStatePayload,
} from "../types/studio";

export interface StandaloneQueryConfig {
  mode: "studio" | "render-pack";
  assetBase: string;
  project: string | null;
  iteration: string | null;
  view: RenderPackView;
  material: string | null;
  glbUrl: string | null;
}

export function parseQueryConfig(): StandaloneQueryConfig {
  const params = new URLSearchParams(window.location.search);
  const rawMode = params.get("mode");
  const mode = rawMode === "render-pack" ? "render-pack" : "studio";

  let assetBase = (params.get("assetBase") ?? "").replace(/\/+$/, "");
  if (!assetBase && window.location.protocol.startsWith("http")) {
    assetBase = window.location.origin.replace(/\/+$/, "");
  }

  const rawView = (params.get("view") ?? "iso") as RenderPackView;
  const validViews: RenderPackView[] = [
    "iso",
    "front",
    "top",
    "right",
    "section_x",
    "section_y",
    "overhang",
  ];
  const view = validViews.includes(rawView) ? rawView : "iso";

  return {
    mode,
    assetBase,
    project: params.get("project"),
    iteration: params.get("iteration"),
    view,
    material: params.get("material"),
    glbUrl: params.get("glb"),
  };
}

function applyHostContextStyles(ctx: McpUiHostContext | undefined): void {
  if (!ctx) return;
  if (ctx.theme) {
    applyDocumentTheme(ctx.theme);
  }
  if (ctx.styles?.variables) {
    applyHostStyleVariables(ctx.styles.variables);
  }
}

function extractStructuredPayload(result: unknown): StudioStatePayload | null {
  if (!result || typeof result !== "object") return null;
  const obj = result as Record<string, unknown>;
  const sc = obj.structuredContent;
  if (sc && typeof sc === "object" && "artifacts" in (sc as Record<string, unknown>)) {
    return sc as StudioStatePayload;
  }
  // Fallback if JSON was returned in text content
  const content = obj.content;
  if (Array.isArray(content)) {
    for (const block of content) {
      if (block && typeof block === "object" && (block as Record<string, unknown>).type === "text") {
        const text = (block as Record<string, unknown>).text;
        if (typeof text === "string" && text.trim().startsWith("{")) {
          try {
            const parsed = JSON.parse(text) as Record<string, unknown>;
            if (parsed && "artifacts" in parsed) {
              return parsed as unknown as StudioStatePayload;
            }
          } catch {
            // ignore non-JSON text
          }
        }
      }
    }
  }
  return null;
}

export interface StudioBridgeCallbacks {
  onStatePayload: (payload: StudioStatePayload) => void;
  onToolInput?: (args: Record<string, unknown>) => void;
  onHostThemeChange?: (theme: "dark" | "light") => void;
  onStatusMessage?: (msg: string) => void;
}

export class StudioMcpBridge {
  private app: App | null = null;
  private connected = false;
  private queryConfig: StandaloneQueryConfig;
  private lastAssetBase = "";
  private capabilities: HostCapabilitiesSummary = {
    connected: false,
    standalone: true,
    canCallServerTool: false,
    canMessage: false,
    canUpdateModelContext: false,
    canOpenLinks: false,
  };

  constructor() {
    this.queryConfig = parseQueryConfig();
    this.lastAssetBase = this.queryConfig.assetBase;
  }

  getQueryConfig(): StandaloneQueryConfig {
    return this.queryConfig;
  }

  getCapabilities(): HostCapabilitiesSummary {
    return { ...this.capabilities };
  }

  async initialize(callbacks: StudioBridgeCallbacks): Promise<HostCapabilitiesSummary> {
    const inIframe = (() => {
      try {
        return window.self !== window.top;
      } catch {
        return true;
      }
    })();

    // In ?mode=render-pack or top-level browser tab, skip iframe handshake cleanly
    if (this.queryConfig.mode === "render-pack" || !inIframe) {
      this.connected = false;
      this.capabilities = {
        connected: false,
        standalone: true,
        canCallServerTool: false,
        canMessage: false,
        canUpdateModelContext: false,
        canOpenLinks: false,
      };
      return this.getCapabilities();
    }

    const app = new App({ name: "3D Harness Studio", version: "0.1.0" }, {});
    this.app = app;

    // CRITICAL (mcp-app-development): register ALL handlers BEFORE app.connect()
    app.ontoolinput = (params) => {
      if (params.arguments && callbacks.onToolInput) {
        callbacks.onToolInput(params.arguments as Record<string, unknown>);
      }
    };

    app.ontoolresult = (result) => {
      const payload = extractStructuredPayload(result);
      if (payload) {
        if (payload.asset_base_url) {
          this.lastAssetBase = payload.asset_base_url.replace(/\/+$/, "");
        }
        callbacks.onStatePayload(payload);
      }
    };

    app.ontoolcancelled = (params) => {
      callbacks.onStatusMessage?.(`Tool cancelled: ${params.reason ?? "cancelled"}`);
    };

    app.onhostcontextchanged = (ctx) => {
      applyHostContextStyles(ctx);
      if (ctx.theme === "dark" || ctx.theme === "light") {
        callbacks.onHostThemeChange?.(ctx.theme);
      }
    };

    // Connect inside an actual iframe with a generous 4s cold-load timeout and clean timer cleanup
    let timeoutId: number | undefined;
    try {
      await Promise.race([
        app.connect(),
        new Promise<never>((_, reject) => {
          timeoutId = window.setTimeout(
            () => reject(new Error("MCP host handshake timeout")),
            4000
          );
        }),
      ]);
      this.connected = true;

      const hostCtx = app.getHostContext();
      applyHostContextStyles(hostCtx);
      if (hostCtx?.theme === "dark" || hostCtx?.theme === "light") {
        callbacks.onHostThemeChange?.(hostCtx.theme);
      }

      const hostCaps = app.getHostCapabilities();
      this.capabilities = {
        connected: true,
        standalone: false,
        canCallServerTool: Boolean(hostCaps?.serverTools),
        canMessage: Boolean(hostCaps?.message),
        canUpdateModelContext: Boolean(hostCaps?.updateModelContext),
        canOpenLinks: Boolean(hostCaps?.openLinks),
      };
    } catch {
      try {
        await app.close();
      } catch {
        // ignore close errors on aborted handshake
      }
      this.connected = false;
      this.app = null;
      this.capabilities = {
        connected: false,
        standalone: true,
        canCallServerTool: false,
        canMessage: false,
        canUpdateModelContext: false,
        canOpenLinks: false,
      };
    } finally {
      if (timeoutId !== undefined) {
        window.clearTimeout(timeoutId);
      }
    }

    return this.getCapabilities();
  }

  resolveAssetUrl(relOrAbsUrl: string | null | undefined, assetBaseOverride?: string): string | null {
    if (!relOrAbsUrl) return null;
    if (/^(https?:|data:|blob:)/i.test(relOrAbsUrl)) {
      return relOrAbsUrl;
    }
    const base = (assetBaseOverride || this.lastAssetBase || this.queryConfig.assetBase).replace(
      /\/+$/,
      ""
    );
    const rel = relOrAbsUrl.startsWith("/") ? relOrAbsUrl : `/${relOrAbsUrl}`;
    return base ? `${base}${rel}` : rel;
  }

  async fetchStudioState(
    projectId?: string | null,
    iteration?: string | null
  ): Promise<StudioStatePayload | null> {
    if (this.connected && this.app && this.capabilities.canCallServerTool) {
      const args: Record<string, unknown> = {};
      if (projectId) args.project_id = projectId;
      if (iteration) args.iteration = iteration;
      const result = await this.app.callServerTool({
        name: "app_get_studio_state",
        arguments: args,
      });
      const payload = extractStructuredPayload(result);
      if (payload?.asset_base_url) {
        this.lastAssetBase = payload.asset_base_url.replace(/\/+$/, "");
      }
      return payload;
    }

    const base = this.lastAssetBase || this.queryConfig.assetBase;
    if (!base) return null;
    const url = new URL(`${base}/api/studio-state`);
    if (projectId) url.searchParams.set("project", projectId);
    if (iteration) url.searchParams.set("iteration", iteration);

    const res = await fetch(url.toString(), { cache: "no-store" });
    if (!res.ok) {
      throw new Error(`GET /api/studio-state failed (${res.status})`);
    }
    const data = (await res.json()) as StudioStatePayload;
    if (data.asset_base_url) {
      this.lastAssetBase = data.asset_base_url.replace(/\/+$/, "");
    }
    return data;
  }

  /**
   * Fetch binary artifact via loopback HTTP first, falling back to `app_get_artifact_b64`
   * MCP tool if direct HTTP fetch fails inside a strict iframe CSP.
   */
  async fetchArtifactBuffer(
    urlOrRelPath: string,
    projectId: string | null,
    assetBase?: string
  ): Promise<ArrayBuffer> {
    const resolved = this.resolveAssetUrl(urlOrRelPath, assetBase);
    if (resolved) {
      try {
        const res = await fetch(resolved, { cache: "no-store" });
        if (res.ok) {
          return await res.arrayBuffer();
        }
      } catch {
        // fall through to MCP base64 fallback
      }
    }

    if (this.connected && this.app && this.capabilities.canCallServerTool && projectId) {
      // Extract rel_path from "/projects/<project_id>/<rel_path>"
      const prefix = `/projects/${projectId}/`;
      const relPath = urlOrRelPath.startsWith(prefix)
        ? urlOrRelPath.slice(prefix.length)
        : urlOrRelPath.replace(/^\/+/, "");

      const result = await this.app.callServerTool({
        name: "app_get_artifact_b64",
        arguments: { project_id: projectId, rel_path: relPath },
      });
      const sc = result.structuredContent as
        | { data_b64?: string; mime_type?: string }
        | undefined;
      if (sc?.data_b64) {
        const binaryStr = atob(sc.data_b64);
        const bytes = new Uint8Array(binaryStr.length);
        for (let i = 0; i < binaryStr.length; i++) {
          bytes[i] = binaryStr.charCodeAt(i);
        }
        return bytes.buffer;
      }
    }

    throw new Error(`Unable to fetch artifact: ${urlOrRelPath}`);
  }

  async saveFeedbackPin(params: {
    project_id: string;
    iteration: string;
    pin: FeedbackPin;
    screenshot_png_b64?: string | null;
    summary?: string;
  }): Promise<{ ok: boolean; message: string; structuredContent?: Record<string, unknown> }> {
    if (!this.connected || !this.app || !this.capabilities.canCallServerTool) {
      return {
        ok: true,
        message: "Pin recorded locally (standalone preview — connect via Antigravity MCP to persist).",
      };
    }

    const args: Record<string, unknown> = {
      project_id: params.project_id,
      iteration: params.iteration,
      pin: params.pin,
    };
    if (params.screenshot_png_b64) {
      args.screenshot_png_b64 = params.screenshot_png_b64;
    }
    if (params.summary) {
      args.summary = params.summary;
    }

    const res = await this.app.callServerTool({
      name: "app_save_feedback_pin",
      arguments: args,
    });
    const text = extractTextFromToolResult(res);
    return {
      ok: !res.isError,
      message: text || (res.isError ? "Failed to save feedback pin" : "Feedback pin saved"),
      structuredContent: res.structuredContent as Record<string, unknown> | undefined,
    };
  }

  async openInBambuStudio(
    projectId: string,
    iteration: string,
    filename = "model.3mf"
  ): Promise<{ ok: boolean; message: string }> {
    if (!this.connected || !this.app || !this.capabilities.canCallServerTool) {
      return {
        ok: false,
        message: "Bambu Studio launch requires Antigravity MCP connection.",
      };
    }
    const res = await this.app.callServerTool({
      name: "app_open_in_bambu_studio",
      arguments: { project_id: projectId, iteration, filename },
    });
    const sc = res.structuredContent as
      | { ok?: boolean; opened?: boolean; status?: string }
      | undefined;
    const ok = !res.isError && sc?.ok !== false && sc?.opened !== false;
    return {
      ok,
      message:
        extractTextFromToolResult(res) ||
        (ok ? "Opened in Bambu Studio" : "Bambu Studio unavailable"),
    };
  }

  async startPrint(
    projectId: string,
    printId: string,
    checklistAck: PrintChecklistAck
  ): Promise<{ ok: boolean; message: string; structuredContent?: Record<string, unknown> }> {
    if (!this.connected || !this.app || !this.capabilities.canCallServerTool) {
      return {
        ok: false,
        message: "Physical print execution requires Antigravity MCP host connection.",
      };
    }
    const res = await this.app.callServerTool({
      name: "app_start_print",
      arguments: {
        project_id: projectId,
        print_id: printId,
        checklist_ack: checklistAck,
      },
    });
    const sc = res.structuredContent as Record<string, unknown> | undefined;
    const ok = !res.isError && sc?.ok !== false && sc?.allowed !== false;
    return {
      ok,
      message: extractTextFromToolResult(res) || (ok ? "Print started" : "Print blocked"),
      structuredContent: sc,
    };
  }

  async startAmsDrying(params: {
    temp_c: number;
    duration_h: number;
    human_pla_removed_confirmed: boolean;
    has_external_24v_adapter: boolean;
    rotate_tray: boolean;
    ams_id?: number;
    project_id?: string | null;
  }): Promise<{ ok: boolean; message: string; structuredContent?: Record<string, unknown> }> {
    if (!this.connected || !this.app || !this.capabilities.canCallServerTool) {
      return {
        ok: false,
        message: "AMS 2 Pro drying requires Antigravity MCP host connection.",
      };
    }
    const args: Record<string, unknown> = {
      temp_c: params.temp_c,
      duration_h: params.duration_h,
      human_pla_removed_confirmed: params.human_pla_removed_confirmed,
      has_external_24v_adapter: params.has_external_24v_adapter,
      rotate_tray: params.rotate_tray,
      ams_id: params.ams_id ?? 0,
    };
    if (params.project_id) {
      args.project_id = params.project_id;
    }
    const res = await this.app.callServerTool({
      name: "app_start_ams_drying",
      arguments: args,
    });
    const sc = res.structuredContent as Record<string, unknown> | undefined;
    const ok = !res.isError && sc?.ok !== false && sc?.allowed !== false;
    return {
      ok,
      message:
        extractTextFromToolResult(res) || (ok ? "AMS drying started" : "AMS drying blocked"),
      structuredContent: sc,
    };
  }

  async captureBedSnapshot(
    projectId?: string | null,
    printId?: string | null
  ): Promise<{ ok: boolean; message: string; snapshotUrl?: string }> {
    if (!this.connected || !this.app || !this.capabilities.canCallServerTool) {
      return { ok: false, message: "Bed snapshot requires Antigravity MCP host connection." };
    }
    const args: Record<string, unknown> = {};
    if (projectId) args.project_id = projectId;
    if (printId) args.print_id = printId;
    const res = await this.app.callServerTool({
      name: "app_capture_bed_snapshot",
      arguments: args,
    });
    const sc = res.structuredContent as
      | { ok?: boolean; rel_url?: string; snapshot_url?: string; url?: string }
      | undefined;
    const ok = !res.isError && sc?.ok !== false;
    return {
      ok,
      message:
        extractTextFromToolResult(res) ||
        (ok ? "Bed snapshot updated" : "Failed to capture bed snapshot"),
      snapshotUrl: sc?.rel_url ?? sc?.snapshot_url ?? sc?.url,
    };
  }

  async selectConcept(
    projectId: string,
    conceptId: string,
    notes = ""
  ): Promise<{ ok: boolean; message: string }> {
    if (!this.connected || !this.app || !this.capabilities.canCallServerTool) {
      return { ok: false, message: "Concept selection requires Antigravity MCP host connection." };
    }
    const res = await this.app.callServerTool({
      name: "app_select_concept",
      arguments: { project_id: projectId, concept_id: conceptId, notes },
    });
    return {
      ok: !res.isError,
      message: extractTextFromToolResult(res) || `Selected concept ${conceptId}`,
    };
  }

  async sendMessage(text: string): Promise<{ ok: boolean; message: string }> {
    if (!this.connected || !this.app || !this.capabilities.canMessage) {
      return {
        ok: false,
        message: "Chat messaging unavailable on this surface (open from a conversation side pane).",
      };
    }
    const res = await this.app.sendMessage({
      role: "user",
      content: [{ type: "text", text }],
    });
    return {
      ok: !res.isError,
      message: res.isError ? "Host rejected chat message" : "Sent to conversation",
    };
  }

  async updateModelContext(text: string): Promise<boolean> {
    if (!this.connected || !this.app || !this.capabilities.canUpdateModelContext) {
      return false;
    }
    await this.app.updateModelContext({
      content: [{ type: "text", text }],
    });
    return true;
  }
}

function extractTextFromToolResult(res: { content?: Array<{ type: string; text?: string }> }): string {
  if (!Array.isArray(res.content)) return "";
  return res.content
    .filter((b) => b.type === "text" && typeof b.text === "string")
    .map((b) => b.text as string)
    .join(" ")
    .trim();
}
