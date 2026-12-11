import test from "node:test";
import assert from "node:assert/strict";
import { parseQueryConfig } from "../src/lib/mcpBridge.ts";
import { createStudioStartup } from "../src/state/useStudioBridge.ts";
import type { StudioStatePayload } from "../src/types/studio.ts";

function payload(project: string, iteration: string) {
  return { active_project_id: project, active_iteration: iteration } as StudioStatePayload;
}

function startup(search = "") {
  const views: StudioStatePayload[] = [];
  const session = createStudioStartup(parseQueryConfig(search), async (project, iteration) => {
    views.push(payload(project ?? "latest", iteration ?? "v099"));
  }, (next) => views.push(next));
  return { session, views };
}

test("late MCP input after the 250 ms fallback still selects the host project and version", async () => {
  const { session, views } = startup();
  await session.fallback();
  assert.deepEqual(views, [payload("latest", "v099")]);
  await session.onToolInput({ project_id: "clip", iteration: "v011" });
  assert.deepEqual(views.at(-1), payload("clip", "v011"));
  session.onStatePayload(payload("latest", "v099"));
  assert.equal(views.length, 2);
  const host = payload("clip", "v011");
  session.onStatePayload(host);
  assert.equal(views.at(-1), host);
});

test("manual navigation wins over the timeout and delayed host events", async () => {
  for (const late of [false, true]) {
    const { session, views } = startup();
    if (late) await session.fallback();
    await session.navigate("owner", "v003");
    const count = views.length;
    if (!late) await session.fallback();
    await session.onToolInput({ project_id: "clip", iteration: "v011" });
    session.onStatePayload(payload("clip", "v011"));
    assert.equal(views.length, count);
    assert.deepEqual(views.at(-1), payload("owner", "v003"));
  }
});

test("host result arriving first avoids a duplicate fallback request", async () => {
  const { session, views } = startup();
  await session.onToolInput({ project_id: "clip", iteration: "v011" });
  session.onStatePayload(payload("clip", "v011"));
  await session.fallback();
  assert.deepEqual(views, [payload("clip", "v011")]);
});

test("Render Pack with a direct GLB never requests project state, even with an asset base", async () => {
  const base = "?mode=render-pack&project=clip&iteration=v011&assetBase=http://127.0.0.1:1234";
  const direct = startup(base + "&glb=/preview.glb");
  await direct.session.fallback();
  assert.deepEqual(direct.views, []);
  const lookup = startup(base);
  await lookup.session.fallback();
  assert.deepEqual(lookup.views, [payload("clip", "v011")]);
});
