import assert from "node:assert/strict";
import test from "node:test";
import {
  CONTRACT_20D_SPECS,
  DEFAULT_AUTOLIFE_GRIPPER_KNOTS,
  VIEW_ACTION_MAP,
  commitNumericDraft,
  isLeftArmIdentityLocked,
  mapGripper01,
  mapGripperOpeningM,
  normalizeGripperKnots,
} from "./roboticsMath.ts";

test("CONTRACT_20D_SPECS covers exact 20D bimanual contract with physical meter gripper unit", () => {
  assert.equal(CONTRACT_20D_SPECS.length, 20);
  assert.equal(CONTRACT_20D_SPECS[9].shortLabel, "L.grip");
  assert.equal(CONTRACT_20D_SPECS[9].unit, "m");
  assert.equal(CONTRACT_20D_SPECS[19].shortLabel, "R.grip");
  assert.equal(CONTRACT_20D_SPECS[19].unit, "m");
});

test("isLeftArmIdentityLocked detects inter_hand I_4 constant lock", () => {
  const lockedMin = [0, 0, 0, 1, 0, 0, 0, 1, 0, 0.058, -0.1, -0.2, -0.05, 0.8, -0.4, -0.2, -0.4, 0.8, -0.1, 0.054];
  const lockedMax = [0, 0, 0, 1, 0, 0, 0, 1, 0, 0.090, 0.1, 0.2, 0.05, 1.0, 0.4, 0.2, 0.4, 1.0, 0.1, 0.090];
  assert.equal(isLeftArmIdentityLocked(lockedMin, lockedMax), true);

  const unlockedMax = [...lockedMax];
  unlockedMax[0] = 0.05;
  assert.equal(isLeftArmIdentityLocked(lockedMin, unlockedMax), false);
});

test("mapGripperOpeningM preserves 1:1 physical opening (45.0mm -> 45.0mm -> 175.0 deg) and saturates >90mm", () => {
  const closed = mapGripperOpeningM(0.0);
  assert.ok(Math.abs(closed.pikaMm - 0.0) < 1e-6);
  assert.ok(Math.abs(closed.autolifeMm - 0.0) < 1e-6);
  assert.ok(Math.abs(closed.motorDeg - 360.0) < 1e-6);
  assert.equal(closed.saturated, false);

  const mid45 = mapGripperOpeningM(0.045);
  assert.ok(Math.abs(mid45.pikaMm - 45.0) < 1e-6);
  assert.ok(Math.abs(mid45.autolifeMm - 45.0) < 1e-6);
  assert.ok(Math.abs(mid45.motorDeg - 175.0) < 1e-6);
  assert.ok(Math.abs(mid45.c1Ratio01 - 0.5) < 1e-6);
  assert.equal(mid45.saturated, false);

  const autoMax = mapGripperOpeningM(0.09);
  assert.ok(Math.abs(autoMax.pikaMm - 90.0) < 1e-6);
  assert.ok(Math.abs(autoMax.autolifeMm - 90.0) < 1e-6);
  assert.ok(Math.abs(autoMax.motorDeg - 0.0) < 1e-6);
  assert.equal(autoMax.saturated, false);

  const pikaMax = mapGripperOpeningM(0.0967);
  assert.ok(Math.abs(pikaMax.pikaMm - 96.7) < 1e-6);
  assert.ok(Math.abs(pikaMax.autolifeMm - 90.0) < 1e-6);
  assert.ok(Math.abs(pikaMax.motorDeg - 0.0) < 1e-6);
  assert.equal(pikaMax.saturated, true);

  // C1 stroke helper maps AutoLife [0, 1] 1:1 on [0, 90] mm
  const c1Half = mapGripper01(0.5);
  assert.ok(Math.abs(c1Half.pikaMm - 45.0) < 1e-6);
  assert.ok(Math.abs(c1Half.autolifeMm - 45.0) < 1e-6);
  assert.ok(Math.abs(c1Half.motorDeg - 175.0) < 1e-6);
});

test("commitNumericDraft clamps safely and falls back on empty/NaN drafts", () => {
  assert.equal(commitNumericDraft("", 8080, 1024, 65535), 8080);
  assert.equal(commitNumericDraft("abc", 10, 1, 100), 10);
  assert.equal(commitNumericDraft("80", 8080, 1024, 65535), 1024);
  assert.equal(commitNumericDraft("99999", 8080, 1024, 65535), 65535);
  assert.equal(commitNumericDraft("12.6", 10, 1, 50, true), 13);
  assert.equal(commitNumericDraft("12.5", 10, 1, 20, false), 12.5);
});

test("normalizeGripperKnots sorts reversed knots and falls back on malformed YAML", () => {
  // Reversed deg order (360 -> 0) gets sorted cleanly to (0 -> 360)
  const reversed = [
    [360, 0.0],
    [250, 0.0225],
    [150, 0.0525],
    [0, 0.09],
  ];
  const norm = normalizeGripperKnots(reversed);
  assert.equal(norm[0][0], 0);
  assert.equal(norm[0][1], 0.09);
  assert.ok(Math.abs(mapGripper01(1.0, 0.0967, norm).autolifeMm - 90.0) < 1e-6);

  // Malformed / NaN / non-monotonic opening falls back safely to DEFAULT_AUTOLIFE_GRIPPER_KNOTS
  assert.deepEqual(normalizeGripperKnots(null), DEFAULT_AUTOLIFE_GRIPPER_KNOTS);
  assert.deepEqual(normalizeGripperKnots([null, [0, "bad"]]), DEFAULT_AUTOLIFE_GRIPPER_KNOTS);
  assert.deepEqual(normalizeGripperKnots([[0, 0.09], [200, null]]), DEFAULT_AUTOLIFE_GRIPPER_KNOTS);
  assert.deepEqual(normalizeGripperKnots([[false, true], [360, ""]]), DEFAULT_AUTOLIFE_GRIPPER_KNOTS);
  assert.deepEqual(
    normalizeGripperKnots([
      [0, 0.02],
      [360, 0.09],
    ]),
    DEFAULT_AUTOLIFE_GRIPPER_KNOTS
  );
  assert.equal(VIEW_ACTION_MAP.calibration.includes("pytest"), true);
});
