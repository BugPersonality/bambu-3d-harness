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

const VALID_RENDER_PACK_VIEWS: readonly RenderPackView[] = [
  "iso",
  "front",
  "top",
  "right",
  "section_x",
  "section_y",
  "overhang",
];

const DISCONNECTED_CAPABILITIES: HostCapabilitiesSummary = {
  connected: false,
  standalone: true,
  canCallServerTool: false,
  canMessage: false,
  canUpdateModelContext: false,
  canOpenLinks: false,
  transportMode: "disconnected",
  standaloneAuthAvailable: false,
  standaloneUnlocked: false,
};

const LOOPBACK_HTTP_ORIGIN_RE = /^http:\/\/(?:127\.0\.0\.1|localhost):\d{1,5}$/i;
const UI_TOKEN_META_SELECTOR = 'meta[name="harness-ui-token"]';
const UI_INTENT_HEADER_NAME = "X-Harness-UI-Intent";
const UI_INTENT_HEADER_VALUE = "1";

export function isLoopbackHttpOrigin(origin: string | null | undefined): boolean {
  if (!origin) return false;
  return LOOPBACK_HTTP_ORIGIN_RE.test(origin.trim().replace(/\/+$/, ""));
}

export interface MinimalMetaElement {
  getAttribute(name: string): string | null;
  remove(): void;
}

export interface MinimalTokenDocument {
  querySelector(selector: string): MinimalMetaElement | null;
}

export interface McpIframeTransportOptions {
  doc?: MinimalTokenDocument | null;
}

/**
 * Antigravity MCP App iframe transport.
 *
 * Captures ``<meta name="harness-ui-token">`` into a private closure variable on
 * initialization, immediately removes the meta tag from the DOM, and attaches the
 * session token on every ``app_*`` server tool call without exposing the raw token.
 */
export class McpIframeTransport {
  private readonly readSecretToken: () => string | null;

  constructor(options?: McpIframeTransportOptions) {
    const doc =
      options?.doc !== undefined
        ? options.doc
        : typeof document !== "undefined"
          ? (document as unknown as MinimalTokenDocument)
          : null;

    let capturedToken: string | null = null;
    if (doc) {
      const meta = doc.querySelector(UI_TOKEN_META_SELECTOR);
      if (meta) {
        const raw = meta.getAttribute("content")?.trim() ?? "";
        if (raw.length > 0) {
          capturedToken = raw;
        }
        meta.remove();
      }
    }
    this.readSecretToken = () => capturedToken;
  }

  hasSessionToken(): boolean {
    return this.readSecretToken() !== null;
  }

  buildToolCallParams(
    name: string,
    args: Record<string, unknown>
  ): {
    name: string;
    arguments: Record<string, unknown>;
    _meta?: Record<string, unknown>;
  } {
    const token = this.readSecretToken();
    if (token && name.startsWith("app_")) {
      return {
        name,
        arguments: { ...args, _ui_token: token },
        _meta: { harness_ui_token: token },
      };
    }
    return { name, arguments: { ...args } };
  }

  async callServerTool(
    app: Pick<App, "callServerTool">,
    name: string,
    args: Record<string, unknown>
  ): Promise<RawAppToolCallResult> {
    const params = this.buildToolCallParams(name, args);
    const res = await app.callServerTool(params as Parameters<App["callServerTool"]>[0]);
    return {
      called: true,
      isError: Boolean(res.isError),
      text: extractTextFromToolResult(res as { content?: Array<{ type: string; text?: string }> }),
      structuredContent: res.structuredContent as Record<string, unknown> | undefined,
    };
  }
}

export interface StandaloneAuthStatus {
  available: boolean;
  unlocked: boolean;
  expiresInS: number;
}

export interface StandaloneUnlockResult {
  ok: boolean;
  unlocked: boolean;
  expiresInS: number;
  message: string;
}

export interface StandaloneHttpTransportOptions {
  fetchImpl?: typeof fetch;
  onAuthChange?: (status: StandaloneAuthStatus) => void;
}

/**
 * Standalone loopback HTTP transport for Codex App / Codex CLI browser sessions.
 *
 * Uses ``credentials: "same-origin"`` HttpOnly cookies unlocked via macOS
 * ``LocalAuthentication`` (``POST /api/ui-auth/unlock``) and sends
 * ``X-Harness-UI-Intent: 1`` on every ``POST /api/ui-actions/<tool_name>`` call.
 */
export class StandaloneHttpTransport {
  private readonly baseUrl: string;
  private readonly fetchFn: typeof fetch;
  private readonly onAuthChange?: (status: StandaloneAuthStatus) => void;
  private authStatus: StandaloneAuthStatus = {
    available: false,
    unlocked: false,
    expiresInS: 0,
  };

  constructor(baseUrl: string, options?: StandaloneHttpTransportOptions) {
    const normalized = baseUrl.trim().replace(/\/+$/, "");
    if (!isLoopbackHttpOrigin(normalized)) {
      throw new Error(`StandaloneHttpTransport requires loopback http origin, got: ${baseUrl}`);
    }
    this.baseUrl = normalized;
    this.fetchFn = options?.fetchImpl ?? fetch;
    this.onAuthChange = options?.onAuthChange;
  }

  getAuthStatus(): StandaloneAuthStatus {
    return { ...this.authStatus };
  }

  private setAuthStatus(next: StandaloneAuthStatus): void {
    this.authStatus = next;
    this.onAuthChange?.({ ...next });
  }

  async checkAuthStatus(): Promise<StandaloneAuthStatus> {
    try {
      const res = await this.fetchFn(`${this.baseUrl}/api/ui-auth/status`, {
        method: "GET",
        credentials: "same-origin",
        cache: "no-store",
      });
      if (!res.ok) {
        this.setAuthStatus({ available: false, unlocked: false, expiresInS: 0 });
        return this.getAuthStatus();
      }
      const data = (await res.json()) as {
        standalone_auth_available?: boolean;
        unlocked?: boolean;
        expires_in_s?: number;
      };
      this.setAuthStatus({
        available: Boolean(data.standalone_auth_available),
        unlocked: Boolean(data.unlocked),
        expiresInS: typeof data.expires_in_s === "number" ? data.expires_in_s : 0,
      });
      return this.getAuthStatus();
    } catch {
      this.setAuthStatus({ available: false, unlocked: false, expiresInS: 0 });
      return this.getAuthStatus();
    }
  }

  async unlock(): Promise<StandaloneUnlockResult> {
    try {
      const res = await this.fetchFn(`${this.baseUrl}/api/ui-auth/unlock`, {
        method: "POST",
        credentials: "same-origin",
        cache: "no-store",
        headers: {
          "Content-Type": "application/json",
          [UI_INTENT_HEADER_NAME]: UI_INTENT_HEADER_VALUE,
        },
        body: "{}",
      });
      const data = (await res.json().catch(() => ({}))) as {
        ok?: boolean;
        unlocked?: boolean;
        expires_in_s?: number;
        message?: string;
        detail?: string;
      };
      const unlocked = res.ok && data.unlocked === true;
      const expiresInS = typeof data.expires_in_s === "number" ? data.expires_in_s : 0;
      this.setAuthStatus({
        available: true,
        unlocked,
        expiresInS,
      });
      return {
        ok: unlocked,
        unlocked,
        expiresInS,
        message:
          data.message ||
          data.detail ||
          (unlocked
            ? "Standalone 3D Studio unlocked via Touch ID."
            : "Touch ID unlock denied or unavailable."),
      };
    } catch (err) {
      this.setAuthStatus({ available: this.authStatus.available, unlocked: false, expiresInS: 0 });
      return {
        ok: false,
        unlocked: false,
        expiresInS: 0,
        message: err instanceof Error ? err.message : "Failed to reach standalone unlock endpoint",
      };
    }
  }

  async lock(): Promise<{ ok: boolean; message: string }> {
    try {
      await this.fetchFn(`${this.baseUrl}/api/ui-auth/lock`, {
        method: "POST",
        credentials: "same-origin",
        cache: "no-store",
        headers: {
          "Content-Type": "application/json",
          [UI_INTENT_HEADER_NAME]: UI_INTENT_HEADER_VALUE,
        },
        body: "{}",
      });
    } catch {
      // Clear local state regardless of network failure
    }
    this.setAuthStatus({ available: this.authStatus.available, unlocked: false, expiresInS: 0 });
    return { ok: true, message: "Standalone 3D Studio locked." };
  }

  async callAppTool(name: string, args: Record<string, unknown>): Promise<RawAppToolCallResult> {
    if (!this.authStatus.unlocked) {
      return {
        called: true,
        isError: true,
        text: "Standalone 3D Studio is locked — click 'Unlock (Touch ID)' in the top bar first.",
        structuredContent: {
          ok: false,
          allowed: false,
          error: "ui_session_locked",
        },
      };
    }

    try {
      const res = await this.fetchFn(
        `${this.baseUrl}/api/ui-actions/${encodeURIComponent(name)}`,
        {
          method: "POST",
          credentials: "same-origin",
          cache: "no-store",
          headers: {
            "Content-Type": "application/json",
            [UI_INTENT_HEADER_NAME]: UI_INTENT_HEADER_VALUE,
          },
          body: JSON.stringify(args),
        }
      );
      const data = (await res.json().catch(() => ({}))) as {
        ok?: boolean;
        isError?: boolean;
        error?: string;
        message?: string;
        detail?: string;
        content?: Array<{ type: string; text?: string }>;
        structuredContent?: Record<string, unknown>;
      };

      if (res.status === 401 && data.error === "ui_session_locked") {
        this.setAuthStatus({ available: true, unlocked: false, expiresInS: 0 });
      }

      const text =
        extractTextFromToolResult(data) ||
        data.message ||
        data.detail ||
        (res.ok ? "" : `Action ${name} rejected (${res.status})`);
      const isError = !res.ok || Boolean(data.isError) || data.ok === false;
      return {
        called: true,
        isError,
        text,
        structuredContent: data.structuredContent,
      };
    } catch (err) {
      return {
        called: true,
        isError: true,
        text: err instanceof Error ? err.message : `Failed calling standalone action ${name}`,
      };
    }
  }
}

export function parseQueryConfig(search?: string, locationOrigin?: string): StandaloneQueryConfig {
  const rawSearch =
    search ?? (typeof window !== "undefined" ? window.location.search : "");
  const params = new URLSearchParams(rawSearch);
  const rawMode = params.get("mode");
  const mode = rawMode === "render-pack" ? "render-pack" : "studio";

  let assetBase = (params.get("assetBase") ?? "").replace(/\/+$/, "");
  if (!assetBase) {
    const origin =
      locationOrigin ??
      (typeof window !== "undefined" && window.location.protocol.startsWith("http")
        ? window.location.origin
        : "");
    assetBase = origin.replace(/\/+$/, "");
  }

  const rawView = (params.get("view") ?? "iso") as RenderPackView;
  const view = VALID_RENDER_PACK_VIEWS.includes(rawView) ? rawView : "iso";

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

export function extractStructuredPayload(result: unknown): StudioStatePayload | null {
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

export function extractTextFromToolResult(res: {
  content?: Array<{ type: string; text?: string }>;
}): string {
  if (!Array.isArray(res.content)) return "";
  return res.content
    .filter((b) => b.type === "text" && typeof b.text === "string")
    .map((b) => b.text as string)
    .join(" ")
    .trim();
}

export interface StudioBridgeCallbacks {
  onStatePayload: (payload: StudioStatePayload) => void;
  onToolInput?: (args: Record<string, unknown>) => void;
  onHostThemeChange?: (theme: "dark" | "light") => void;
  onStatusMessage?: (msg: string) => void;
  onCapabilitiesChange?: (capabilities: HostCapabilitiesSummary) => void;
}

export interface StudioServerToolCaller {
  (req: {
    name: string;
    arguments?: Record<string, unknown>;
  }): Promise<{
    isError?: boolean;
    content?: Array<{ type: string; text?: string }>;
    structuredContent?: Record<string, unknown>;
  }>;
}

export interface StudioMcpBridgeOptions {
  querySearch?: string;
  locationOrigin?: string;
  serverToolCaller?: StudioServerToolCaller;
  doc?: MinimalTokenDocument | null;
  fetchImpl?: typeof fetch;
}

interface RawAppToolCallResult {
  called: boolean;
  isError: boolean;
  text: string;
  structuredContent?: Record<string, unknown>;
}

export class StudioMcpBridge {
  private app: App | null = null;
  private connected = false;
  private initSeq = 0;
  private queryConfig: StandaloneQueryConfig;
  private lastAssetBase = "";
  private capabilities: HostCapabilitiesSummary = { ...DISCONNECTED_CAPABILITIES };
  private customToolCaller: StudioServerToolCaller | null = null;
  private readonly iframeTransport: McpIframeTransport;
  private standaloneTransport: StandaloneHttpTransport | null = null;
  private readonly fetchImpl?: typeof fetch;
  private onCapabilitiesChange?: (capabilities: HostCapabilitiesSummary) => void;

  constructor(options?: StudioMcpBridgeOptions) {
    this.queryConfig = parseQueryConfig(options?.querySearch, options?.locationOrigin);
    this.lastAssetBase = this.queryConfig.assetBase;
    this.customToolCaller = options?.serverToolCaller ?? null;
    this.iframeTransport = new McpIframeTransport({ doc: options?.doc });
    this.fetchImpl = options?.fetchImpl;
  }

  getQueryConfig(): StandaloneQueryConfig {
    return this.queryConfig;
  }

  getCapabilities(): HostCapabilitiesSummary {
    return { ...this.capabilities };
  }

  hasUiSessionToken(): boolean {
    return this.iframeTransport.hasSessionToken();
  }

  private emitCapabilities(next: HostCapabilitiesSummary): void {
    this.capabilities = { ...next };
    this.onCapabilitiesChange?.(this.getCapabilities());
  }

  async unlockStandalone(): Promise<StandaloneUnlockResult> {
    if (!this.standaloneTransport) {
      return {
        ok: false,
        unlocked: false,
        expiresInS: 0,
        message: "Standalone Touch ID unlock is only available on loopback 3D Studio.",
      };
    }
    return this.standaloneTransport.unlock();
  }

  async lockStandalone(): Promise<{ ok: boolean; message: string }> {
    if (!this.standaloneTransport) {
      return { ok: true, message: "Standalone controls are already locked." };
    }
    return this.standaloneTransport.lock();
  }

  private async closeAppInstance(app: App | null): Promise<void> {
    if (!app) return;
    app.ontoolinput = undefined;
    app.ontoolresult = undefined;
    app.ontoolcancelled = undefined;
    app.onhostcontextchanged = undefined;
    try {
      await app.close();
    } catch {
      // ignore close errors during teardown / aborted handshake
    }
  }

  /**
   * Cleanly tear down any active or in-flight MCP App host connection.
   * Safe to call from React `<StrictMode>` effect cleanups and unmount hooks.
   */
  async dispose(): Promise<void> {
    this.initSeq += 1;
    const prevApp = this.app;
    this.app = null;
    this.connected = false;
    this.standaloneTransport = null;
    this.onCapabilitiesChange = undefined;
    this.capabilities = { ...DISCONNECTED_CAPABILITIES };
    await this.closeAppInstance(prevApp);
  }

  async initialize(callbacks: StudioBridgeCallbacks): Promise<HostCapabilitiesSummary> {
    // Invalidate any prior connection or in-flight handshake (StrictMode double-mount safe)
    const seq = ++this.initSeq;
    const prevApp = this.app;
    this.app = null;
    this.connected = false;
    this.standaloneTransport = null;
    this.onCapabilitiesChange = callbacks.onCapabilitiesChange;
    if (prevApp) {
      await this.closeAppInstance(prevApp);
    }
    if (seq !== this.initSeq) {
      return this.getCapabilities();
    }

    const inIframe = (() => {
      try {
        return typeof window !== "undefined" && window.self !== window.top;
      } catch {
        return true;
      }
    })();

    // In ?mode=render-pack or top-level browser tab, skip iframe handshake cleanly
    if (this.queryConfig.mode === "render-pack" || !inIframe) {
      this.connected = false;
      if (this.queryConfig.mode !== "render-pack" && isLoopbackHttpOrigin(this.lastAssetBase)) {
        const transport = new StandaloneHttpTransport(this.lastAssetBase, {
          fetchImpl: this.fetchImpl,
          onAuthChange: (auth) => {
            if (seq !== this.initSeq) return;
            this.emitCapabilities({
              ...DISCONNECTED_CAPABILITIES,
              canCallServerTool: auth.available && auth.unlocked,
              transportMode: "standalone-http",
              standaloneAuthAvailable: auth.available,
              standaloneUnlocked: auth.unlocked,
            });
          },
        });
        this.standaloneTransport = transport;
        const status = await transport.checkAuthStatus();
        if (seq !== this.initSeq) {
          return this.getCapabilities();
        }
        this.emitCapabilities({
          ...DISCONNECTED_CAPABILITIES,
          canCallServerTool: status.available && status.unlocked,
          transportMode: "standalone-http",
          standaloneAuthAvailable: status.available,
          standaloneUnlocked: status.unlocked,
        });
        return this.getCapabilities();
      }
      this.emitCapabilities({ ...DISCONNECTED_CAPABILITIES });
      return this.getCapabilities();
    }

    const app = new App({ name: "3D Harness Studio", version: "0.1.0" }, {});
    this.app = app;

    // CRITICAL (mcp-app-development): register ALL handlers BEFORE app.connect()
    app.ontoolinput = (params) => {
      if (seq !== this.initSeq) return;
      if (params.arguments && callbacks.onToolInput) {
        callbacks.onToolInput(params.arguments as Record<string, unknown>);
      }
    };

    app.ontoolresult = (result) => {
      if (seq !== this.initSeq) return;
      const payload = extractStructuredPayload(result);
      if (payload) {
        if (payload.asset_base_url) {
          this.lastAssetBase = payload.asset_base_url.replace(/\/+$/, "");
        }
        callbacks.onStatePayload(payload);
      }
    };

    app.ontoolcancelled = (params) => {
      if (seq !== this.initSeq) return;
      callbacks.onStatusMessage?.(`Tool cancelled: ${params.reason ?? "cancelled"}`);
    };

    app.onhostcontextchanged = (ctx) => {
      if (seq !== this.initSeq) return;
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

      // If dispose() or a newer initialize() ran while connecting, close this stale instance
      if (seq !== this.initSeq) {
        await this.closeAppInstance(app);
        return this.getCapabilities();
      }

      this.connected = true;

      const hostCtx = app.getHostContext();
      applyHostContextStyles(hostCtx);
      if (hostCtx?.theme === "dark" || hostCtx?.theme === "light") {
        callbacks.onHostThemeChange?.(hostCtx.theme);
      }

      const hostCaps = app.getHostCapabilities();
      this.emitCapabilities({
        connected: true,
        standalone: false,
        canCallServerTool: Boolean(hostCaps?.serverTools),
        canMessage: Boolean(hostCaps?.message),
        canUpdateModelContext: Boolean(hostCaps?.updateModelContext),
        canOpenLinks: Boolean(hostCaps?.openLinks),
        transportMode: "mcp-iframe",
        standaloneAuthAvailable: false,
        standaloneUnlocked: false,
      });
    } catch {
      await this.closeAppInstance(app);
      if (seq === this.initSeq) {
        this.connected = false;
        this.app = null;
        this.emitCapabilities({ ...DISCONNECTED_CAPABILITIES });
      }
    } finally {
      if (timeoutId !== undefined) {
        window.clearTimeout(timeoutId);
      }
    }

    return this.getCapabilities();
  }

  private async callAppTool(
    name: string,
    args: Record<string, unknown>
  ): Promise<RawAppToolCallResult> {
    if (this.customToolCaller) {
      const params = this.iframeTransport.buildToolCallParams(name, args);
      const res = await this.customToolCaller({ name: params.name, arguments: params.arguments });
      return {
        called: true,
        isError: Boolean(res.isError),
        text: extractTextFromToolResult(res),
        structuredContent: res.structuredContent as Record<string, unknown> | undefined,
      };
    }
    if (this.connected && this.app && this.capabilities.canCallServerTool) {
      return this.iframeTransport.callServerTool(this.app, name, args);
    }
    if (this.standaloneTransport) {
      return this.standaloneTransport.callAppTool(name, args);
    }
    return { called: false, isError: true, text: "" };
  }

  resolveAssetUrl(
    relOrAbsUrl: string | null | undefined,
    assetBaseOverride?: string
  ): string | null {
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
    iteration?: string | null,
    signal?: AbortSignal
  ): Promise<StudioStatePayload | null> {
    if (this.connected && this.app && this.capabilities.canCallServerTool) {
      const args: Record<string, unknown> = {};
      if (projectId) args.project_id = projectId;
      if (iteration) args.iteration = iteration;
      const result = await this.iframeTransport.callServerTool(
        this.app,
        "app_get_studio_state",
        args
      );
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

    const res = await fetch(url.toString(), { cache: "no-store", signal });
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
    assetBase?: string,
    signal?: AbortSignal
  ): Promise<ArrayBuffer> {
    const resolved = this.resolveAssetUrl(urlOrRelPath, assetBase);
    if (resolved) {
      try {
        const res = await fetch(resolved, { cache: "no-store", signal });
        if (res.ok) {
          return await res.arrayBuffer();
        }
      } catch (err) {
        if (signal?.aborted) {
          throw err;
        }
        // fall through to MCP base64 fallback
      }
    }

    if (projectId) {
      const prefix = `/projects/${projectId}/`;
      const relPath = urlOrRelPath.startsWith(prefix)
        ? urlOrRelPath.slice(prefix.length)
        : urlOrRelPath.replace(/^\/+/, "");

      const call = await this.callAppTool("app_get_artifact_b64", {
        project_id: projectId,
        rel_path: relPath,
      });
      const dataB64 = call.structuredContent?.data_b64;
      if (call.called && typeof dataB64 === "string" && dataB64.length > 0) {
        const binaryStr = atob(dataB64);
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
    const args: Record<string, unknown> = {
      project_id: params.project_id,
      iteration: params.iteration,
      pin: params.pin,
    };
    if (params.screenshot_png_b64) args.screenshot_png_b64 = params.screenshot_png_b64;
    if (params.summary) args.summary = params.summary;

    const call = await this.callAppTool("app_save_feedback_pin", args);
    if (!call.called) {
      return {
        ok: true,
        message: "Pin recorded locally (standalone preview — connect via Antigravity MCP to persist).",
      };
    }
    return {
      ok: !call.isError,
      message: call.text || (call.isError ? "Failed to save feedback pin" : "Feedback pin saved"),
      structuredContent: call.structuredContent,
    };
  }

  async openInBambuStudio(
    projectId: string,
    iteration: string,
    filename = "model.3mf"
  ): Promise<{ ok: boolean; message: string }> {
    const call = await this.callAppTool("app_open_in_bambu_studio", {
      project_id: projectId,
      iteration,
      filename,
    });
    if (!call.called) {
      return {
        ok: false,
        message: "Bambu Studio launch requires Antigravity MCP connection.",
      };
    }
    const sc = call.structuredContent as { ok?: boolean; opened?: boolean } | undefined;
    const ok = !call.isError && sc?.ok !== false && sc?.opened !== false;
    return {
      ok,
      message: call.text || (ok ? "Opened in Bambu Studio" : "Bambu Studio unavailable"),
    };
  }

  async startPrint(
    projectId: string,
    printId: string,
    checklistAck: PrintChecklistAck
  ): Promise<{ ok: boolean; message: string; structuredContent?: Record<string, unknown> }> {
    const call = await this.callAppTool("app_start_print", {
      project_id: projectId,
      print_id: printId,
      checklist_ack: checklistAck,
    });
    if (!call.called) {
      return {
        ok: false,
        message: "Physical print execution requires Antigravity MCP host connection.",
      };
    }
    const sc = call.structuredContent;
    const ok = !call.isError && sc?.ok !== false && sc?.allowed !== false;
    return {
      ok,
      message: call.text || (ok ? "Print started" : "Print blocked"),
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
    const args: Record<string, unknown> = {
      temp_c: params.temp_c,
      duration_h: params.duration_h,
      human_pla_removed_confirmed: params.human_pla_removed_confirmed,
      has_external_24v_adapter: params.has_external_24v_adapter,
      rotate_tray: params.rotate_tray,
      ams_id: params.ams_id ?? 0,
    };
    if (params.project_id) args.project_id = params.project_id;

    const call = await this.callAppTool("app_start_ams_drying", args);
    if (!call.called) {
      return {
        ok: false,
        message: "AMS 2 Pro drying requires Antigravity MCP host connection.",
      };
    }
    const sc = call.structuredContent;
    const ok = !call.isError && sc?.ok !== false && sc?.allowed !== false;
    return {
      ok,
      message: call.text || (ok ? "AMS drying started" : "AMS drying blocked"),
      structuredContent: sc,
    };
  }

  async captureBedSnapshot(
    projectId?: string | null,
    printId?: string | null
  ): Promise<{ ok: boolean; message: string; snapshotUrl?: string }> {
    const args: Record<string, unknown> = {};
    if (projectId) args.project_id = projectId;
    if (printId) args.print_id = printId;

    const call = await this.callAppTool("app_capture_bed_snapshot", args);
    if (!call.called) {
      return { ok: false, message: "Bed snapshot requires Antigravity MCP host connection." };
    }
    const sc = call.structuredContent as
      | { ok?: boolean; rel_url?: string; snapshot_url?: string; url?: string }
      | undefined;
    const ok = !call.isError && sc?.ok !== false;
    return {
      ok,
      message: call.text || (ok ? "Bed snapshot updated" : "Failed to capture bed snapshot"),
      snapshotUrl: sc?.rel_url ?? sc?.snapshot_url ?? sc?.url,
    };
  }

  async pausePrint(
    projectId?: string | null,
    reason = "Paused by user in 3D Studio"
  ): Promise<{ ok: boolean; message: string; structuredContent?: Record<string, unknown> }> {
    const args: Record<string, unknown> = {
      reason,
    };
    if (projectId) args.project_id = projectId;

    const call = await this.callAppTool("app_pause_print", args);
    if (!call.called) {
      return {
        ok: false,
        message: "Pausing an active print requires Antigravity MCP or Touch ID standalone session.",
      };
    }
    const sc = call.structuredContent;
    const ok = !call.isError && sc?.ok !== false && sc?.paused !== false;
    return {
      ok,
      message: call.text || (ok ? "Print paused" : "Failed to pause print"),
      structuredContent: sc,
    };
  }

  async resumePrint(
    projectId: string,
    printId: string,
    humanIssueResolvedConfirmed: boolean
  ): Promise<{ ok: boolean; message: string; structuredContent?: Record<string, unknown> }> {
    if (humanIssueResolvedConfirmed !== true) {
      return {
        ok: false,
        message: "Human confirmation that the issue is resolved is required before resuming.",
      };
    }
    const call = await this.callAppTool("app_resume_print", {
      project_id: projectId,
      print_id: printId,
      human_issue_resolved_confirmed: true,
    });
    if (!call.called) {
      return {
        ok: false,
        message: "Resuming a physical print requires Antigravity MCP host connection.",
      };
    }
    const sc = call.structuredContent;
    const ok = !call.isError && sc?.ok !== false && sc?.allowed !== false && sc?.resumed !== false;
    return {
      ok,
      message: call.text || (ok ? "Print resumed" : "Print resume blocked"),
      structuredContent: sc,
    };
  }

  async stopPrint(
    projectId: string,
    printId: string,
    confirmCancel: boolean,
    reason = "Cancelled by user in 3D Studio"
  ): Promise<{ ok: boolean; message: string; structuredContent?: Record<string, unknown> }> {
    if (confirmCancel !== true) {
      return {
        ok: false,
        message: "Explicit cancel confirmation (confirm_cancel=true) is required to stop a print.",
      };
    }
    const call = await this.callAppTool("app_stop_print", {
      project_id: projectId,
      print_id: printId,
      confirm_cancel: true,
      reason,
    });
    if (!call.called) {
      return {
        ok: false,
        message: "Stopping a physical print requires Antigravity MCP host connection.",
      };
    }
    const sc = call.structuredContent;
    const ok = !call.isError && sc?.ok !== false && sc?.allowed !== false && sc?.stopped !== false;
    return {
      ok,
      message: call.text || (ok ? "Print stopped" : "Print stop blocked"),
      structuredContent: sc,
    };
  }

  async skipObjects(
    projectId: string,
    printId: string,
    objectIds: number[],
    humanSkipConfirmed: boolean
  ): Promise<{ ok: boolean; message: string; structuredContent?: Record<string, unknown> }> {
    if (humanSkipConfirmed !== true) {
      return {
        ok: false,
        message: "Human confirmation is required before skipping plate objects.",
      };
    }
    const cleanIds = Array.from(
      new Set(objectIds.filter((id) => Number.isInteger(id) && id >= 0))
    ).sort((a, b) => a - b);
    if (cleanIds.length === 0) {
      return {
        ok: false,
        message: "Select at least one valid plate object identify_id to skip.",
      };
    }
    const call = await this.callAppTool("app_skip_objects", {
      project_id: projectId,
      print_id: printId,
      object_ids: cleanIds,
      human_skip_confirmed: true,
    });
    if (!call.called) {
      return {
        ok: false,
        message: "Skipping plate objects requires Antigravity MCP host connection.",
      };
    }
    const sc = call.structuredContent;
    const ok = !call.isError && sc?.ok !== false && sc?.allowed !== false && sc?.skipped !== false;
    return {
      ok,
      message: call.text || (ok ? "Selected objects skipped" : "Skip objects blocked"),
      structuredContent: sc,
    };
  }

  async setChamberLight(
    on: boolean,
    projectId?: string | null
  ): Promise<{ ok: boolean; message: string; structuredContent?: Record<string, unknown> }> {
    const args: Record<string, unknown> = { on: Boolean(on) };
    if (projectId) args.project_id = projectId;

    const call = await this.callAppTool("app_set_chamber_light", args);
    if (!call.called) {
      return {
        ok: false,
        message: "Chamber LED control requires Antigravity MCP host connection.",
      };
    }
    const sc = call.structuredContent;
    const ok = !call.isError && sc?.ok !== false;
    return {
      ok,
      message:
        call.text || (ok ? `Chamber LED turned ${on ? "ON" : "OFF"}` : "Chamber LED toggle failed"),
      structuredContent: sc,
    };
  }

  async acknowledgeWatchdogAlert(
    projectId: string,
    printId: string,
    eventId: string,
    dismiss = true
  ): Promise<{ ok: boolean; message: string; structuredContent?: Record<string, unknown> }> {
    const cleanEventId = eventId.trim();
    if (!cleanEventId) {
      return { ok: false, message: "Missing alert event_id to acknowledge." };
    }
    const call = await this.callAppTool("app_acknowledge_watchdog_alert", {
      project_id: projectId,
      print_id: printId,
      event_id: cleanEventId,
      dismiss: Boolean(dismiss),
    });
    if (!call.called) {
      return {
        ok: false,
        message: "Dismissing watchdog alerts requires Antigravity MCP host connection.",
      };
    }
    const sc = call.structuredContent;
    const ok = !call.isError && sc?.ok !== false && sc?.acknowledged !== false;
    return {
      ok,
      message: call.text || (ok ? "Watchdog alert dismissed" : "Failed to dismiss alert"),
      structuredContent: sc,
    };
  }

  async selectConcept(
    projectId: string,
    conceptId: string,
    notes = ""
  ): Promise<{ ok: boolean; message: string }> {
    const call = await this.callAppTool("app_select_concept", {
      project_id: projectId,
      concept_id: conceptId,
      notes,
    });
    if (!call.called) {
      return { ok: false, message: "Concept selection requires Antigravity MCP host connection." };
    }
    return {
      ok: !call.isError,
      message: call.text || `Selected concept ${conceptId}`,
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
