import path from "node:path";
import { chromium } from "playwright";

const url = process.env.HARNESS_RENDER_URL;
const outDir = process.env.HARNESS_RENDER_OUT;
const views = JSON.parse(process.env.HARNESS_RENDER_VIEWS || "[]");
const viewportW = Number.parseInt(process.env.HARNESS_VIEWPORT_W || "772", 10);
const viewportH = Number.parseInt(process.env.HARNESS_VIEWPORT_H || "406", 10);

if (!url || !outDir) {
  throw new Error("Missing HARNESS_RENDER_URL or HARNESS_RENDER_OUT");
}

const browser = await chromium.launch({
  headless: true,
  args: ["--use-angle=metal", "--enable-gpu", "--ignore-gpu-blocklist"],
});

try {
  const page = await browser.newPage({
    viewport: { width: viewportW, height: viewportH },
    deviceScaleFactor: 1,
  });
  await page.goto(url, { waitUntil: "domcontentloaded", timeout: 20000 });
  await page.waitForFunction(() => window.__HARNESS_STUDIO_READY__ === true, {
    timeout: 20000,
  });

  for (const view of views) {
    await page.evaluate(async (v) => {
      if (
        window.__HARNESS_STUDIO__ &&
        typeof window.__HARNESS_STUDIO__.setView === "function"
      ) {
        await window.__HARNESS_STUDIO__.setView(v);
      }
      await new Promise((r) =>
        requestAnimationFrame(() => requestAnimationFrame(r))
      );
    }, view);
    const outFile = path.join(outDir, `${view}.png`);
    const canvas = page.locator("canvas").first();
    if ((await canvas.count()) > 0) {
      await canvas.screenshot({ path: outFile });
    } else {
      await page.screenshot({ path: outFile });
    }
  }
} finally {
  await browser.close();
}
