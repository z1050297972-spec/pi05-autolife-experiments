/**
 * Pure, deterministic domain math & interaction helpers for π0.5 AutoLife Studio.
 * Zero DOM dependencies — directly covered by automated Node TypeScript unit tests.
 */

export interface Dim20Spec {
  index: number;
  arm: "left" | "right";
  group: "xyz" | "rot6d" | "gripper";
  shortLabel: string;
  unit: string;
  identityTarget: number | null;
}

export const CONTRACT_20D_SPECS: readonly Dim20Spec[] = [
  { index: 0, arm: "left", group: "xyz", shortLabel: "L.dx", unit: "m", identityTarget: 0 },
  { index: 1, arm: "left", group: "xyz", shortLabel: "L.dy", unit: "m", identityTarget: 0 },
  { index: 2, arm: "left", group: "xyz", shortLabel: "L.dz", unit: "m", identityTarget: 0 },
  { index: 3, arm: "left", group: "rot6d", shortLabel: "L.r11", unit: "", identityTarget: 1 },
  { index: 4, arm: "left", group: "rot6d", shortLabel: "L.r21", unit: "", identityTarget: 0 },
  { index: 5, arm: "left", group: "rot6d", shortLabel: "L.r31", unit: "", identityTarget: 0 },
  { index: 6, arm: "left", group: "rot6d", shortLabel: "L.r12", unit: "", identityTarget: 0 },
  { index: 7, arm: "left", group: "rot6d", shortLabel: "L.r22", unit: "", identityTarget: 1 },
  { index: 8, arm: "left", group: "rot6d", shortLabel: "L.r32", unit: "", identityTarget: 0 },
  { index: 9, arm: "left", group: "gripper", shortLabel: "L.grip", unit: "m", identityTarget: null },
  { index: 10, arm: "right", group: "xyz", shortLabel: "R.dx", unit: "m", identityTarget: null },
  { index: 11, arm: "right", group: "xyz", shortLabel: "R.dy", unit: "m", identityTarget: null },
  { index: 12, arm: "right", group: "xyz", shortLabel: "R.dz", unit: "m", identityTarget: null },
  { index: 13, arm: "right", group: "rot6d", shortLabel: "R.r11", unit: "", identityTarget: null },
  { index: 14, arm: "right", group: "rot6d", shortLabel: "R.r21", unit: "", identityTarget: null },
  { index: 15, arm: "right", group: "rot6d", shortLabel: "R.r31", unit: "", identityTarget: null },
  { index: 16, arm: "right", group: "rot6d", shortLabel: "R.r12", unit: "", identityTarget: null },
  { index: 17, arm: "right", group: "rot6d", shortLabel: "R.r22", unit: "", identityTarget: null },
  { index: 18, arm: "right", group: "rot6d", shortLabel: "R.r32", unit: "", identityTarget: null },
  { index: 19, arm: "right", group: "gripper", shortLabel: "R.grip", unit: "m", identityTarget: null },
];

/**
 * Detect whether Left Arm SE(3) dims [0..8] are algebraically locked to I_4
 * (characteristic invariant of canonical_inter_hand_e_star_20d observation.state).
 */
export function isLeftArmIdentityLocked(
  minArr?: number[],
  maxArr?: number[],
  tol = 1e-5
): boolean {
  if (!minArr || !maxArr || minArr.length < 9 || maxArr.length < 9) return false;
  for (let i = 0; i < 9; i++) {
    const target = CONTRACT_20D_SPECS[i].identityTarget;
    if (target === null) continue;
    if (Math.abs(minArr[i] - target) > tol || Math.abs(maxArr[i] - target) > tol) {
      return false;
    }
  }
  return true;
}

export type GripperKnot = [number, number]; // [motor_deg, opening_m]

export const DEFAULT_AUTOLIFE_GRIPPER_KNOTS: readonly GripperKnot[] = [
  [0.0, 0.09],
  [150.0, 0.0525],
  [250.0, 0.0225],
  [360.0, 0.0],
];

/**
 * Validate and normalize YAML calibration_knots_deg_m (`[motor_deg, opening_m][]`).
 * Requires >=2 finite pairs sorted by strictly increasing motor_deg and strictly decreasing opening_m >= 0.
 * Falls back cleanly to DEFAULT_AUTOLIFE_GRIPPER_KNOTS if malformed.
 */
export function normalizeGripperKnots(rawKnots?: unknown): readonly GripperKnot[] {
  if (!Array.isArray(rawKnots) || rawKnots.length < 2) {
    return DEFAULT_AUTOLIFE_GRIPPER_KNOTS;
  }
  const parsed: GripperKnot[] = [];
  for (const item of rawKnots) {
    if (
      !Array.isArray(item) ||
      item.length < 2 ||
      typeof item[0] !== "number" ||
      typeof item[1] !== "number"
    ) {
      return DEFAULT_AUTOLIFE_GRIPPER_KNOTS;
    }
    const deg = item[0];
    const openM = item[1];
    if (!Number.isFinite(deg) || !Number.isFinite(openM) || deg < 0 || openM < 0) {
      return DEFAULT_AUTOLIFE_GRIPPER_KNOTS;
    }
    parsed.push([deg, openM]);
  }
  parsed.sort((a, b) => a[0] - b[0]);
  for (let i = 0; i < parsed.length - 1; i++) {
    if (parsed[i + 1][0] <= parsed[i][0] || parsed[i + 1][1] >= parsed[i][1]) {
      return DEFAULT_AUTOLIFE_GRIPPER_KNOTS;
    }
  }
  if (parsed[0][1] - parsed[parsed.length - 1][1] <= 1e-6) {
    return DEFAULT_AUTOLIFE_GRIPPER_KNOTS;
  }
  return parsed;
}

function lookupMotorDegFromOpeningM(
  targetAutoM: number,
  validKnots: readonly GripperKnot[]
): number {
  let motorDeg = validKnots[validKnots.length - 1][0];
  for (let i = 0; i < validKnots.length - 1; i++) {
    const [deg0, open0] = validKnots[i];
    const [deg1, open1] = validKnots[i + 1];
    const hi = Math.max(open0, open1);
    const lo = Math.min(open0, open1);
    if (targetAutoM <= hi + 1e-9 && targetAutoM >= lo - 1e-9) {
      const span = open0 - open1;
      const ratio = Math.abs(span) < 1e-12 ? 0 : (open0 - targetAutoM) / span;
      motorDeg = deg0 + ratio * (deg1 - deg0);
      break;
    }
  }
  return motorDeg;
}

/**
 * 1:1 physical opening mapping in meters `d in [0, pikaMaxOpenM]` (no [0, 1] proportional distortion):
 * - Pika physical opening (m / mm)
 * - AutoLife 310 physical opening (m / mm, saturating > maxAutoM to maxAutoM)
 * - AutoLife 310 C1 stroke ratio [0, 1] and 4-knot piecewise-linear motor target angle (deg)
 */
export function mapGripperOpeningM(
  openingMRaw: number,
  pikaMaxOpenM = 0.0967,
  knots: readonly GripperKnot[] = DEFAULT_AUTOLIFE_GRIPPER_KNOTS
): {
  pikaM: number;
  pikaMm: number;
  autolifeM: number;
  autolifeMm: number;
  c1Ratio01: number;
  motorDeg: number;
  saturated: boolean;
} {
  const safePikaM = Number.isFinite(pikaMaxOpenM) && pikaMaxOpenM > 0 ? pikaMaxOpenM : 0.0967;
  const validKnots = normalizeGripperKnots(knots);
  const maxAutoM = validKnots[0][1];
  const minAutoM = validKnots[validKnots.length - 1][1];
  const upperPolicyM = Math.max(safePikaM, maxAutoM);
  const pikaM = Math.max(0, Math.min(upperPolicyM, Number.isFinite(openingMRaw) ? openingMRaw : 0));
  const autolifeM = Math.max(minAutoM, Math.min(maxAutoM, pikaM));
  const autoSpan = Math.max(1e-12, maxAutoM - minAutoM);
  const c1Ratio01 = Math.max(0, Math.min(1, (autolifeM - minAutoM) / autoSpan));
  const motorDeg = lookupMotorDegFromOpeningM(autolifeM, validKnots);

  return {
    pikaM,
    pikaMm: pikaM * 1000,
    autolifeM,
    autolifeMm: autolifeM * 1000,
    c1Ratio01,
    motorDeg,
    saturated: pikaM > maxAutoM + 1e-9,
  };
}

/**
 * Map AutoLife C1 internal stroke ratio g in [0, 1] (0 = 0.00 m / 360 deg, 1 = 0.090 m / 0 deg)
 * under 1:1 physical opening alignment.
 */
export function mapGripper01(
  gRaw: number,
  pikaMaxOpenM = 0.0967,
  knots: readonly GripperKnot[] = DEFAULT_AUTOLIFE_GRIPPER_KNOTS
): {
  g: number;
  pikaMm: number;
  autolifeMm: number;
  motorDeg: number;
} {
  const g = Math.max(0, Math.min(1, Number.isFinite(gRaw) ? gRaw : 0));
  const validKnots = normalizeGripperKnots(knots);
  const maxAutoM = validKnots[0][1];
  const minAutoM = validKnots[validKnots.length - 1][1];
  const targetAutoM = minAutoM + g * (maxAutoM - minAutoM);
  const mapped = mapGripperOpeningM(targetAutoM, pikaMaxOpenM, validKnots);

  return {
    g,
    pikaMm: mapped.pikaMm,
    autolifeMm: mapped.autolifeMm,
    motorDeg: mapped.motorDeg,
  };
}

/**
 * Parse and clamp a user numeric draft without snapping mid-typing to 0/NaN.
 */
export function commitNumericDraft(
  draft: string,
  fallback: number,
  min: number,
  max: number,
  integer = true
): number {
  const trimmed = draft.trim();
  if (!trimmed) return fallback;
  const num = Number(trimmed);
  if (!Number.isFinite(num)) return fallback;
  const rounded = integer ? Math.round(num) : num;
  return Math.max(min, Math.min(max, rounded));
}

export const VIEW_ACTION_MAP: Record<string, string[]> = {
  data: ["raw_sync_filter", "umi_strip", "train_dry_run"],
  calibration: [
    "embodiment_prepare_mock",
    "embodiment_prepare_solve",
    "embodiment_probe_eye_dry",
    "pytest",
  ],
  training: ["train_dry_run", "train_launch_script"],
  verification: ["e2e_playback", "stage_audit", "robot_safety_mock", "pytest"],
  deploy: ["sync_310_dry_run", "sync_310_live", "workstation_server_start", "robot_client_dry_run"],
};
