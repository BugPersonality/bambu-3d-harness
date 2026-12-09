import test from "node:test";
import assert from "node:assert/strict";
import * as THREE from "three";
import { createOverhangShaderMaterial } from "../src/components/viewport/OverhangMaterial.ts";
import { cadToThreeMm, computePresetCameraPose } from "../src/lib/coords.ts";
import {
  buildFilamentPresets,
  FILAMENT_PRESET_LIST,
  presetFromMaterialId,
  resolveFilamentPreset,
} from "../src/lib/materials.ts";
import { parseQueryConfig } from "../src/lib/mcpBridge.ts";
import {
  resolveActiveViewAsset,
  resolvePrimaryModelSource,
} from "../src/state/useModelAssets.ts";
import {
  createInitialViewportState,
  viewportReducer,
} from "../src/state/useViewportState.ts";
import type { CalibrationProfile, StudioViewAsset } from "../src/types/studio.ts";

test("OverhangMaterial includes tonemapping_fragment and colorspace_fragment for dark filaments", () => {
  const mat = createOverhangShaderMaterial({
    materialId: "petg_cf",
    baseColorHex: "#525B6B",
  });
  try {
    const fragIdx = mat.fragmentShader.indexOf("gl_FragColor = vec4(color, 1.0);");
    const tmIdx = mat.fragmentShader.indexOf("#include <tonemapping_fragment>");
    const csIdx = mat.fragmentShader.indexOf("#include <colorspace_fragment>");
    assert.ok(fragIdx >= 0, "Expected gl_FragColor assignment");
    assert.ok(tmIdx > fragIdx, "Expected #include <tonemapping_fragment> after gl_FragColor");
    assert.ok(csIdx > tmIdx, "Expected #include <colorspace_fragment> after tonemapping_fragment");
    assert.ok(typeof THREE.ShaderChunk.tonemapping_fragment === "string");
    assert.ok(typeof THREE.ShaderChunk.colorspace_fragment === "string");
  } finally {
    mat.dispose();
  }
});

test("computePresetCameraPose fits perspective frustum tightly across aspect ratios, FOVs, and part shapes", () => {
  const shapes: Array<{ name: string; bbox: [number, number, number] }> = [
    { name: "wide_plate", bbox: [180, 60, 15] },
    { name: "cube", bbox: [40, 40, 40] },
    { name: "tall_post", bbox: [24, 24, 110] },
    { name: "small_pin", bbox: [10, 10, 10] },
  ];
  const viewports = [
    { fovDeg: 38, aspect: 772 / 406 },
    { fovDeg: 38, aspect: 1.0 },
    { fovDeg: 50, aspect: 0.75 },
  ];

  for (const shape of shapes) {
    const model = {
      centerCadMm: [0, 0, shape.bbox[2] * 0.5] as [number, number, number],
      bboxSizeCadMm: shape.bbox,
    };
    for (const vp of viewports) {
      const pose = computePresetCameraPose("iso", model, vp);
      const camPos = new THREE.Vector3(...pose.position);
      const target = new THREE.Vector3(...pose.target);

      const cam = new THREE.PerspectiveCamera(vp.fovDeg, vp.aspect, 0.5, 4000);
      cam.position.copy(camPos);
      cam.lookAt(target);
      cam.updateMatrixWorld(true);
      cam.updateProjectionMatrix();

      // Project all 8 bounding-box corners into NDC [-1, 1]
      const hx = shape.bbox[0] * 0.5;
      const hy = shape.bbox[2] * 0.5;
      const hz = shape.bbox[1] * 0.5;
      const cThree = cadToThreeMm(model.centerCadMm);
      let minX = Infinity;
      let maxX = -Infinity;
      let minY = Infinity;
      let maxY = -Infinity;

      for (const sx of [-1, 1]) {
        for (const sy of [-1, 1]) {
          for (const sz of [-1, 1]) {
            const p = new THREE.Vector3(
              cThree[0] + sx * hx,
              cThree[1] + sy * hy,
              cThree[2] + sz * hz
            );
            p.project(cam);
            minX = Math.min(minX, p.x);
            maxX = Math.max(maxX, p.x);
            minY = Math.min(minY, p.y);
            maxY = Math.max(maxY, p.y);
          }
        }
      }

      // Every corner stays strictly inside the viewport (zero clipping)
      assert.ok(minX > -0.95 && maxX < 0.95, `${shape.name} X clipped: [${minX}, ${maxX}]`);
      assert.ok(minY > -0.95 && maxY < 0.95, `${shape.name} Y clipped: [${minY}, ${maxY}]`);
      // Limiting axis fills ~60-85% of the frame (matching the software rasterizer)
      const fillX = (maxX - minX) / 2;
      const fillY = (maxY - minY) / 2;
      const maxFill = Math.max(fillX, fillY);
      assert.ok(
        maxFill >= 0.58 && maxFill <= 0.85,
        `${shape.name} (${vp.aspect.toFixed(2)}) expected ~65% fill, got ${(maxFill * 100).toFixed(1)}%`
      );
    }
  }

  // Wide plate distance must be significantly tighter than legacy 1.9 * 1.192 * 180 = 407.7 mm
  const widePose = computePresetCameraPose(
    "iso",
    { centerCadMm: [0, 0, 7.5], bboxSizeCadMm: [180, 60, 15] },
    { fovDeg: 38, aspect: 772 / 406 }
  );
  const wideDist = new THREE.Vector3(...widePose.position).distanceTo(
    new THREE.Vector3(...widePose.target)
  );
  assert.ok(wideDist < 300, `Expected tight perspective distance <300mm, got ${wideDist.toFixed(1)}mm`);
});

test("materials.ts hydrates AMS slots dynamically and never defaults pla_basic to pla_yellow", () => {
  // Without calibration, pla_basic / null must resolve to neutral pla_white (not pla_yellow!)
  assert.equal(presetFromMaterialId("pla_basic"), "pla_white");
  assert.equal(presetFromMaterialId(null), "pla_white");
  assert.equal(presetFromMaterialId("petg_cf"), "petg_cf_black");
  assert.deepEqual(buildFilamentPresets(null), FILAMENT_PRESET_LIST);
  assert.deepEqual(buildFilamentPresets({ ams_slots: [] }), FILAMENT_PRESET_LIST);

  // Default workshop layout (Slot 1 Yellow, Slot 2 White, Slot 3 Red, Slot 4 PETG-CF Black)
  const workshopCal: Partial<CalibrationProfile> = {
    ams_slots: [
      { slot: 1, material_id: "pla_basic", color_name: "Yellow", color_hex: "#F4D03F", finish: "satin" },
      { slot: 2, material_id: "pla_basic", color_name: "White", color_hex: "#F8F9FA", finish: "satin" },
      { slot: 3, material_id: "pla_basic", color_name: "Red", color_hex: "#DC2626", finish: "satin" },
      { slot: 4, material_id: "petg_cf", color_name: "Black", color_hex: "#1F2937", finish: "matte_carbon" },
    ],
  };
  assert.equal(presetFromMaterialId("pla_basic", workshopCal), "pla_white");
  assert.equal(presetFromMaterialId("petg_cf", workshopCal), "petg_cf_black");
  assert.equal(resolveFilamentPreset("petg_cf_black", workshopCal).colorHex, "#1F2937");

  // Custom AMS calibration without white -> selects first PLA slot and respects custom hex/finish
  const customCal: Partial<CalibrationProfile> = {
    ams_slots: [
      { slot: 2, material_id: "pla_basic", color_name: "Forest Green", color_hex: "#15803D", finish: "matte" },
      { slot: 1, material_id: "pla_basic", color_name: "Ocean Blue", color_hex: "#0284C7", finish: "gloss" },
      { slot: 4, material_id: "petg_cf", color_name: "Graphite", color_hex: "#374151", finish: "matte_carbon" },
    ],
  };
  const hydrated = buildFilamentPresets(customCal);
  assert.deepEqual(
    hydrated.map((p) => p.id),
    ["pla_ocean_blue", "pla_forest_green", "petg_cf_graphite"]
  );
  assert.equal(hydrated[0].colorHex, "#0284C7");
  assert.equal(hydrated[0].clearcoat, 0.45); // gloss finish
  assert.equal(hydrated[1].roughness, 0.72); // matte finish
  assert.equal(hydrated[2].isCarbonFiber, true);

  assert.equal(presetFromMaterialId("pla_basic", customCal), "pla_ocean_blue");
  assert.equal(presetFromMaterialId("petg_cf", customCal), "petg_cf_graphite");
  assert.equal(resolveFilamentPreset("pla_ocean_blue", customCal).colorHex, "#0284C7");
  assert.equal(resolveFilamentPreset("nonexistent_id", customCal).id, "pla_ocean_blue");

  // Viewport reducer syncs hydrated presets and preserves manual spool override
  let state = createInitialViewportState(parseQueryConfig("?project=demo"));
  assert.equal(state.filamentPreset, "pla_white");
  state = viewportReducer(state, {
    type: "SYNC_MATERIAL_PRESET",
    materialId: "pla_basic",
    calibration: customCal,
  });
  assert.equal(state.filamentPreset, "pla_ocean_blue");
  state = viewportReducer(state, { type: "SET_FILAMENT_PRESET", preset: "pla_forest_green" });
  state = viewportReducer(state, {
    type: "SYNC_MATERIAL_PRESET",
    materialId: "petg_cf",
    calibration: customCal,
  });
  assert.equal(state.filamentPreset, "pla_forest_green");
});

test("multi-plate and assembly.glb view switcher resolves GLB/3MF sources cleanly without breaking single-plate mode", () => {
  const multiViews: StudioViewAsset[] = [
    {
      id: "assembly",
      label: "Assembly",
      kind: "assembly",
      glb_url: "/projects/p1/iterations/v001/assembly.glb",
      stl_url: null,
      model_3mf_url: null,
    },
    {
      id: "plate:plate_a",
      label: "Plate A",
      kind: "plate",
      glb_url: "/projects/p1/iterations/v001/plates/plate_a/preview.glb",
      stl_url: null,
      model_3mf_url: null,
    },
    {
      id: "plate:plate_b",
      label: "Plate B",
      kind: "plate",
      glb_url: null,
      stl_url: null,
      model_3mf_url: "/projects/p1/iterations/v001/plates/plate_b/model.3mf",
    },
  ];

  // Single-plate iteration -> activeViewAsset is null and primary source uses root preview.glb
  assert.equal(resolveActiveViewAsset([], null), null);
  assert.deepEqual(
    resolvePrimaryModelSource({
      queryGlbUrl: null,
      renderPackMode: false,
      previewGlbUrl: "/projects/p1/iterations/v001/preview.glb",
      modelStlUrl: null,
      model3mfUrl: null,
      selectedViewAsset: null,
    }),
    { url: "/projects/p1/iterations/v001/preview.glb", format: "glb" }
  );

  // Multi-plate interactive switching: default -> Assembly -> Plate A (glb) -> Plate B (3mf)
  let state = createInitialViewportState(parseQueryConfig("?project=p1"));
  assert.equal(state.activeViewAssetId, null);

  const defaultView = resolveActiveViewAsset(multiViews, state.activeViewAssetId);
  assert.equal(defaultView?.id, "assembly");
  assert.deepEqual(
    resolvePrimaryModelSource({
      queryGlbUrl: null,
      renderPackMode: false,
      previewGlbUrl: "/projects/p1/iterations/v001/preview.glb",
      modelStlUrl: null,
      model3mfUrl: null,
      selectedViewAsset: defaultView,
    }),
    { url: "/projects/p1/iterations/v001/assembly.glb", format: "glb" }
  );

  state = viewportReducer(state, { type: "SET_VIEW_ASSET", assetId: "plate:plate_a" });
  const plateA = resolveActiveViewAsset(multiViews, state.activeViewAssetId);
  assert.deepEqual(
    resolvePrimaryModelSource({
      queryGlbUrl: null,
      renderPackMode: false,
      previewGlbUrl: "/projects/p1/iterations/v001/preview.glb",
      modelStlUrl: null,
      model3mfUrl: null,
      selectedViewAsset: plateA,
    }),
    { url: "/projects/p1/iterations/v001/plates/plate_a/preview.glb", format: "glb" }
  );

  state = viewportReducer(state, { type: "SET_VIEW_ASSET", assetId: "plate:plate_b" });
  const plateB = resolveActiveViewAsset(multiViews, state.activeViewAssetId);
  assert.deepEqual(
    resolvePrimaryModelSource({
      queryGlbUrl: null,
      renderPackMode: false,
      previewGlbUrl: "/projects/p1/iterations/v001/preview.glb",
      modelStlUrl: null,
      model3mfUrl: null,
      selectedViewAsset: plateB,
    }),
    { url: "/projects/p1/iterations/v001/plates/plate_b/model.3mf", format: "3mf" }
  );

  // Render Pack mode always stays pinned to audited preview.glb even when view_assets exist
  assert.deepEqual(
    resolvePrimaryModelSource({
      queryGlbUrl: null,
      renderPackMode: true,
      previewGlbUrl: "/projects/p1/iterations/v001/preview.glb",
      modelStlUrl: null,
      model3mfUrl: null,
      selectedViewAsset: plateB,
    }),
    { url: "/projects/p1/iterations/v001/preview.glb", format: "glb" }
  );
});
