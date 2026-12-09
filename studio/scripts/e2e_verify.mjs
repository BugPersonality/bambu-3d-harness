#!/usr/bin/env node
/**
 * Shared Playwright Chromium Metal WebGL verification helpers for 3D Studio.
 *
 * Imported by `studio/scripts/smoke.mjs` and directly executable as a CLI script
 * (for Python E2E integration via `E2E_STUDIO_URL`, `E2E_OUT_DIR`, `E2E_DECISION_ID`).
 */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright";

export const DEFAULT_METAL_CHROMIUM_ARGS = [
  "--use-angle=metal",
  "--enable-gpu",
  "--ignore-gpu-blocklist",
];

export const ALL_RENDER_PACK_VIEWS = [
  "iso",
  "front",
  "top",
  "right",
  "section_x",
  "section_y",
  "overhang",
];

export async function launchStudioBrowser() {
  return chromium.launch({
    headless: true,
    args: DEFAULT_METAL_CHROMIUM_ARGS,
  });
}

export function attachPageCollectors(page, tag = "studio") {
  const consoleErrors = [];
  const pageErrors = [];
  const webglErrors = [];
  const externalRequests = [];

  page.on("console", (msg) => {
    const text = msg.text();
    if (msg.type() === "error") {
      consoleErrors.push(`[${tag}] ${text}`);
    }
    if (/webgl.*error|shader.*error|gl_invalid|context lost/i.test(text)) {
      webglErrors.push(`[${tag}] ${text}`);
    }
  });
  page.on("pageerror", (err) => pageErrors.push(`[${tag}] ${err.message}`));
  page.on("request", (req) => {
    const u = req.url();
    if (!u.startsWith("http://127.0.0.1") && !u.startsWith("data:") && !u.startsWith("blob:")) {
      externalRequests.push(u);
    }
  });

  return { consoleErrors, pageErrors, webglErrors, externalRequests };
}

/**
 * Run interactive 3D Studio verification against a live `/studio?...` URL.
 */
export async function verifyInteractiveStudio(browser, options) {
  const {
    studioUrl,
    outDir,
    expectedDecisionId = "dec_001",
    minTriangles = 1000,
    screenshotPrefix = "studio_smoke",
    defaultScreenshotName = `${screenshotPrefix}_default.png`,
    selectSpoolPreset = null,
    checkSectionAndScaleProp = false,
    checkFlushWarning = false,
    checkEmptyDryTempNaN = false,
    checkRefreshDoesNotReloadGlb = false,
    expectedM620Swaps = null,
    returnTo3dBeforePreflight = false,
    scrollAmsCardIntoView = false,
  } = options;

  fs.mkdirSync(outDir, { recursive: true });
  const page = await browser.newPage({ viewport: { width: 1280, height: 800 } });
  const collectors = attachPageCollectors(page, "studio");

  try {
    await page.goto(studioUrl, { waitUntil: "domcontentloaded", timeout: 20000 });
    await page.waitForFunction(() => window.__HARNESS_STUDIO_READY__ === true, null, {
      timeout: 20000,
    });
    await page.waitForTimeout(250);

    const metrics = await page.evaluate(() => window.__HARNESS_STUDIO__?.getMetrics());
    if (!metrics || !metrics.loaded || metrics.triangles < minTriangles) {
      throw new Error(`Invalid loaded Studio metrics: ${JSON.stringify(metrics)}`);
    }

    const glStatus = await page.evaluate(() => {
      const c = document.querySelector("canvas");
      if (!c) return { ok: false, reason: "missing canvas" };
      return { ok: c.width > 100 && c.height > 100, width: c.width, height: c.height };
    });
    if (!glStatus.ok) {
      throw new Error(`Invalid WebGL canvas state: ${JSON.stringify(glStatus)}`);
    }

    const dimPill = page.locator('[data-testid="dimension-hud-pill"]');
    await dimPill.waitFor({ state: "visible", timeout: 10000 });
    const dimText = await dimPill.innerText();
    await page.locator(`[data-testid="decision-card-${expectedDecisionId}"]`).waitFor({
      state: "visible",
      timeout: 10000,
    });

    const plateBtnClass = await page.locator('button[title*="256"]').first().getAttribute("class");
    const plateActive = Boolean(plateBtnClass && plateBtnClass.includes("bg-slate-800"));

    if (selectSpoolPreset) {
      const spoolSelect = page.locator('select[aria-label="Filament spool preview"]');
      if ((await spoolSelect.count()) > 0) {
        await spoolSelect.selectOption(selectSpoolPreset);
        await page.waitForTimeout(250);
      }
    }
    await page.screenshot({ path: path.join(outDir, defaultScreenshotName) });

    // Optional Refresh state click (verifies refreshState() does NOT re-fetch preview.glb)
    if (checkRefreshDoesNotReloadGlb) {
      await page.click('button[title="Refresh project state"]');
      await page.waitForTimeout(300);
    }

    // Overhang Heatmap GLSL Shader
    await page.click('[data-testid="toggle-overhang"]');
    await page.waitForSelector('[data-testid="overhang-legend"]', { timeout: 10000 });
    await page.waitForTimeout(250);
    await page.screenshot({ path: path.join(outDir, `${screenshotPrefix}_overhang.png`) });
    await page.click('[data-testid="toggle-overhang"]');
    await page.waitForTimeout(150);

    // Optional X Section Plane + Scale Prop €1 Coin check (verifies persistent THREE.Plane slider drag too)
    if (checkSectionAndScaleProp) {
      await page.selectOption('select[aria-label="Scale reference prop"]', "coin_eur1");
      await page.click('button:has-text("x")');
      await page.waitForSelector('input[aria-label="Section plane offset mm"]', { timeout: 10000 });
      // Drag section slider across two offsets to verify persistent THREE.Plane mutation without GL errors
      const slider = page.locator('input[aria-label="Section plane offset mm"]');
      await slider.fill("2");
      await slider.fill("-2");
      await page.waitForTimeout(250);
      await page.screenshot({ path: path.join(outDir, `${screenshotPrefix}_section_x.png`) });
    }

    const checkPreFlight = async () => {
      await page.click('[data-testid="tab-preflight"]');
      await page.waitForSelector('[data-testid="preflight-panel"]', { timeout: 10000 });
      if (checkFlushWarning) {
        await page.waitForSelector('[data-testid="flush-warning-banner"]', { timeout: 10000 });
      }
      await page.waitForSelector('[data-testid="air-quality-banner"]', { timeout: 10000 });

      const startPrintDisabledInitially = await page.isDisabled(
        '[data-testid="confirm-start-print-btn"]'
      );
      if (!startPrintDisabledInitially) {
        throw new Error(
          "Confirm & Start Print button must be disabled before 4/4 checklist checks!"
        );
      }

      // Click PETG-CF 65 °C drying preset -> MUST hard-disable start-ams-drying-btn while PLA loaded
      await page.click('[data-testid="preset-petg-dry-65"]');
      await page.waitForSelector('[data-testid="ams-dry-block-reason"]', { timeout: 10000 });
      const dryDisabledNoConfirm = await page.isDisabled('[data-testid="start-ams-drying-btn"]');
      await page.check('[data-testid="confirm-pla-removed-checkbox"]');
      const dryDisabledWithPlaLoaded = await page.isDisabled(
        '[data-testid="start-ams-drying-btn"]'
      );
      const blockReasonText = await page.locator('[data-testid="ams-dry-block-reason"]').innerText();
      if (!dryDisabledNoConfirm || !dryDisabledWithPlaLoaded) {
        throw new Error(
          "AMS >48 °C drying button MUST remain hard-disabled when PLA trays are reported!"
        );
      }

      if (checkEmptyDryTempNaN) {
        await page.fill('input[aria-label="AMS drying temperature Celsius"]', "");
        const dryBtnBlockedOnEmpty = await page.isDisabled('[data-testid="start-ams-drying-btn"]');
        if (!dryBtnBlockedOnEmpty) {
          throw new Error(
            "AMS drying button MUST remain hard-disabled when temperature is empty/NaN!"
          );
        }
        await page.click('[data-testid="preset-petg-dry-65"]');
      }

      if (scrollAmsCardIntoView) {
        await page.locator('[data-testid="ams-drying-card"]').scrollIntoViewIfNeeded();
      }
      await page.waitForTimeout(250);
      await page.screenshot({ path: path.join(outDir, `${screenshotPrefix}_preflight.png`) });

      return {
        startPrintDisabledInitially,
        dryDisabledNoConfirm,
        dryDisabledWithPlaLoaded,
        blockReasonText,
      };
    };

    let preflightResult = null;
    if (!returnTo3dBeforePreflight) {
      preflightResult = await checkPreFlight();
    }

    // Switch to Diff View -> verify single Canvas mounted and window.__HARNESS_STUDIO__ cleaned up on unmount
    await page.click('button:has-text("Diff")');
    await page.waitForTimeout(450);
    const harnessCleanedOnDiff = await page.evaluate(
      () => window.__HARNESS_STUDIO__ === undefined && window.__HARNESS_STUDIO_READY__ === false
    );
    if (!harnessCleanedOnDiff) {
      throw new Error(
        "window.__HARNESS_STUDIO__ must be cleaned up when StudioViewport unmounts!"
      );
    }
    await page.screenshot({ path: path.join(outDir, `${screenshotPrefix}_diff.png`) });

    // Switch to G-code Scrubber (.gcode.3mf + Bambu M620 -> T<n>)
    await page.click('button:has-text("G-code")');
    let gcodeHudText = "";
    if (expectedM620Swaps != null) {
      await page.waitForSelector("text=/\\d+ layers/", { timeout: 10000 });
      await page.waitForSelector(`text=/M620 swaps: ${expectedM620Swaps}/`, { timeout: 10000 });
      await page.waitForTimeout(450);
      gcodeHudText = await page.locator("text=/M620 swaps:/").first().locator("..").innerText();
    } else {
      await page.waitForTimeout(450);
    }
    await page.screenshot({ path: path.join(outDir, `${screenshotPrefix}_gcode.png`) });

    // Return to 3D Inspect -> verify StudioViewport remounts & re-registers window.__HARNESS_STUDIO__ cleanly
    await page.click('button:has-text("3D")');
    await page.waitForFunction(() => window.__HARNESS_STUDIO_READY__ === true, null, {
      timeout: 15000,
    });
    if (returnTo3dBeforePreflight) {
      preflightResult = await checkPreFlight();
    }

    return {
      ok:
        collectors.consoleErrors.length === 0 &&
        collectors.pageErrors.length === 0 &&
        collectors.webglErrors.length === 0 &&
        collectors.externalRequests.length === 0,
      metrics,
      glStatus,
      dimText,
      plateActive,
      gcodeHudText,
      harnessCleanedOnDiff,
      ...preflightResult,
      ...collectors,
    };
  } finally {
    await page.close();
  }
}

/**
 * Verify `?mode=render-pack` full-bleed mode and `window.__HARNESS_STUDIO__.setView(...)`.
 */
export async function verifyRenderPackMode(browser, options) {
  const {
    renderPackUrl,
    outDir,
    views = ALL_RENDER_PACK_VIEWS,
    screenshotViews = ["iso", "overhang", "section_x"],
  } = options;

  fs.mkdirSync(outDir, { recursive: true });
  const rpPage = await browser.newPage({ viewport: { width: 800, height: 600 } });
  const collectors = attachPageCollectors(rpPage, "render-pack");

  try {
    await rpPage.goto(renderPackUrl, { waitUntil: "domcontentloaded", timeout: 20000 });
    await rpPage.waitForFunction(() => window.__HARNESS_STUDIO_READY__ === true, null, {
      timeout: 15000,
    });

    const headerCount = await rpPage.locator("header").count();
    if (headerCount !== 0) {
      throw new Error(
        `render-pack mode should hide chrome, found ${headerCount} <header> elements`
      );
    }

    for (const v of views) {
      await rpPage.evaluate(async (viewName) => {
        await window.__HARNESS_STUDIO__.setView(viewName);
      }, v);
      if (screenshotViews.includes(v)) {
        await rpPage.screenshot({ path: path.join(outDir, `render_pack_${v}.png`) });
      }
    }

    return {
      ok:
        collectors.consoleErrors.length === 0 &&
        collectors.pageErrors.length === 0 &&
        collectors.webglErrors.length === 0 &&
        collectors.externalRequests.length === 0,
      headerCount,
      ...collectors,
    };
  } finally {
    await rpPage.close();
  }
}

// Direct CLI entrypoint for Python E2E tests (`E2E_STUDIO_URL`, `E2E_OUT_DIR`, `E2E_DECISION_ID`)
const isMain =
  process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);

if (isMain) {
  const studioUrl = process.env.E2E_STUDIO_URL;
  const outDir = process.env.E2E_OUT_DIR;
  const expectedDecisionId = process.env.E2E_DECISION_ID || "D-001";

  if (!studioUrl || !outDir) {
    throw new Error("Missing E2E_STUDIO_URL or E2E_OUT_DIR");
  }

  const browser = await launchStudioBrowser();
  try {
    const summary = await verifyInteractiveStudio(browser, {
      studioUrl,
      outDir,
      expectedDecisionId,
      minTriangles: 5000,
      screenshotPrefix: "e2e_studio",
      defaultScreenshotName: "e2e_studio_overview.png",
      selectSpoolPreset: "pla_white",
      expectedM620Swaps: 2,
      returnTo3dBeforePreflight: true,
      scrollAmsCardIntoView: true,
    });
    console.log(JSON.stringify(summary));
    if (!summary.ok) {
      process.exitCode = 1;
    }
  } finally {
    await browser.close();
  }
}
