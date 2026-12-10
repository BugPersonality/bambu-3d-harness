import test from "node:test";
import assert from "node:assert/strict";
import { evaluatePlateBounds } from "../src/state/plateBounds.ts";
import {
  computeScalePropPlacement,
  SCALE_PROP_CLEARANCE_MM,
} from "../src/components/viewport/scalePropLayout.ts";
import { P2S_BUILD_VOLUME_MM } from "../src/lib/coords.ts";

function boxesOverlapXZ(
  aMinX: number,
  aMaxX: number,
  aMinZ: number,
  aMaxZ: number,
  bMinX: number,
  bMaxX: number,
  bMinZ: number,
  bMaxZ: number
): boolean {
  return aMaxX > bMinX && aMinX < bMaxX && aMaxZ > bMinZ && aMinZ < bMaxZ;
}

test("evaluatePlateBounds flags first-quadrant off-center 216x154x98 model as OFF PLATE", () => {
  const res = evaluatePlateBounds(
    {
      bboxMinCadMm: [0, 0, 0],
      bboxMaxCadMm: [216, 154, 98],
      bboxSizeCadMm: [216, 154, 98],
    },
    P2S_BUILD_VOLUME_MM
  );

  assert.equal(res.outOfBounds, true);
  assert.equal(res.exceedsPlateBounds, true);
  assert.equal(res.exceedsSize, false);
  assert.equal(res.overhangPosXMm, 88);
  assert.equal(res.overhangPosYMm, 26);
  assert.ok(res.summaryLabel?.includes("OFF PLATE"));
  assert.ok(res.summaryLabel?.includes("+88.0 mm +X"));
  assert.ok(res.summaryLabel?.includes("+26.0 mm +Y"));
});

test("evaluatePlateBounds passes centered 216x154x98 and small [0..20] models cleanly", () => {
  const centered = evaluatePlateBounds(
    {
      bboxMinCadMm: [-108, -77, 0],
      bboxMaxCadMm: [108, 77, 98],
      bboxSizeCadMm: [216, 154, 98],
    },
    P2S_BUILD_VOLUME_MM
  );
  assert.equal(centered.outOfBounds, false);
  assert.equal(centered.exceedsPlateBounds, false);
  assert.equal(centered.summaryLabel, null);

  const smallQ1 = evaluatePlateBounds(
    {
      bboxMinCadMm: [0, 0, 0],
      bboxMaxCadMm: [20, 20, 10],
      bboxSizeCadMm: [20, 20, 10],
    },
    P2S_BUILD_VOLUME_MM
  );
  assert.equal(smallQ1.outOfBounds, false);
  assert.equal(smallQ1.exceedsPlateBounds, false);
});

test("evaluatePlateBounds flags Z out-of-range and QA OFF_CENTER_EXCEEDS_PLATE finding", () => {
  const zLow = evaluatePlateBounds(
    {
      bboxMinCadMm: [-10, -10, -1.5],
      bboxMaxCadMm: [10, 10, 20],
      bboxSizeCadMm: [20, 20, 21.5],
    },
    P2S_BUILD_VOLUME_MM
  );
  assert.equal(zLow.outOfBounds, true);
  assert.equal(zLow.exceedsPlateBounds, true);

  const qaOnly = evaluatePlateBounds(null, P2S_BUILD_VOLUME_MM, {
    exceeds_build_volume: false,
    findings: [
      {
        code: "OFF_CENTER_EXCEEDS_PLATE",
        severity: "fail",
        message: "Model exceeds canonical centered plate bounds.",
      },
    ],
  });
  assert.equal(qaOnly.outOfBounds, true);
  assert.equal(qaOnly.exceedsPlateBounds, true);
  assert.ok(qaOnly.summaryLabel?.includes("OFF PLATE"));
});

test("computeScalePropPlacement never clips inside wide centered 216x154 mm model", () => {
  const modelMinCad: [number, number, number] = [-108, -77, 0];
  const modelMaxCad: [number, number, number] = [108, 77, 98];
  // Three.js XZ model box: X in [-108, 108], Z in [-77, 77]
  const mMinX = -108;
  const mMaxX = 108;
  const mMinZ = -77;
  const mMaxZ = 77;

  for (const propId of ["coin_eur1", "aa_battery", "credit_card"] as const) {
    const p = computeScalePropPlacement(propId, modelMinCad, modelMaxCad, null);
    const [cx, , cz] = p.positionThree;
    const [hx, hz] = p.halfExtentsXZ;
    const pMinX = cx - hx;
    const pMaxX = cx + hx;
    const pMinZ = cz - hz;
    const pMaxZ = cz + hz;

    assert.equal(
      boxesOverlapXZ(pMinX, pMaxX, pMinZ, pMaxZ, mMinX, mMaxX, mMinZ, mMaxZ),
      false,
      `${propId} overlapped wide 216x154 model at (${cx}, ${cz})`
    );

    // Confirm separation gap >= SCALE_PROP_CLEARANCE_MM along at least one axis
    const gapX = Math.max(pMinX - mMaxX, mMinX - pMaxX);
    const gapZ = Math.max(pMinZ - mMaxZ, mMinZ - pMaxZ);
    assert.ok(
      Math.max(gapX, gapZ) >= SCALE_PROP_CLEARANCE_MM - 0.01,
      `${propId} clearance too small: gapX=${gapX}, gapZ=${gapZ}`
    );

    // Coin and AA battery must fit completely on the 256x256 P2S plate AND avoid front-left cutter
    if (propId === "coin_eur1" || propId === "aa_battery") {
      assert.ok(pMinX >= -128 && pMaxX <= 128, `${propId} X out of plate: [${pMinX}, ${pMaxX}]`);
      assert.ok(pMinZ >= -128 && pMaxZ <= 128, `${propId} Z out of plate: [${pMinZ}, ${pMaxZ}]`);
      assert.equal(
        boxesOverlapXZ(pMinX, pMaxX, pMinZ, pMaxZ, -128, -110, 100, 128),
        false,
        `${propId} overlapped front-left cutter zone`
      );
    }
  }
});

test("computeScalePropPlacement places props right of compact parts and outside near-full-bed parts", () => {
  const compact = computeScalePropPlacement("coin_eur1", [-20, -20, 0], [20, 20, 25], null);
  assert.equal(compact.side, "right");
  assert.ok(compact.positionThree[0] - compact.halfExtentsXZ[0] >= 20 + SCALE_PROP_CLEARANCE_MM - 0.01);

  const huge = computeScalePropPlacement("aa_battery", [-120, -120, 0], [120, 120, 30], null);
  const [hx, hz] = huge.halfExtentsXZ;
  assert.equal(
    boxesOverlapXZ(
      huge.positionThree[0] - hx,
      huge.positionThree[0] + hx,
      huge.positionThree[2] - hz,
      huge.positionThree[2] + hz,
      -120,
      120,
      -120,
      120
    ),
    false,
    "Scale prop must never clip inside near-full-bed model"
  );
});
