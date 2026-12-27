import type { AutolifeSnapshot } from "../types";

interface Props {
  wsMinM?: number[] | null;
  wsMaxM?: number[] | null;
  tableHeightM?: number | null;
  snapshot?: AutolifeSnapshot | null;
}

const DEFAULT_MIN: [number, number, number] = [0.06, -0.6, 0.45];
const DEFAULT_MAX: [number, number, number] = [0.7, 0.6, 1.3];

function sanitizeVec3(
  raw: number[] | null | undefined,
  fallback: [number, number, number]
): [number, number, number] {
  if (
    Array.isArray(raw) &&
    raw.length >= 3 &&
    Number.isFinite(raw[0]) &&
    Number.isFinite(raw[1]) &&
    Number.isFinite(raw[2])
  ) {
    return [raw[0], raw[1], raw[2]];
  }
  return fallback;
}

export function SafetyEnvelopeSvg({ wsMinM, wsMaxM, tableHeightM, snapshot }: Props) {
  const rawMin = sanitizeVec3(wsMinM, DEFAULT_MIN);
  const rawMax = sanitizeVec3(wsMaxM, DEFAULT_MAX);
  const xMin = Math.min(rawMin[0], rawMax[0]);
  const xMax = Math.max(rawMin[0], rawMax[0]);
  const yMin = Math.min(rawMin[1], rawMax[1]);
  const yMax = Math.max(rawMin[1], rawMax[1]);
  const zMin = Math.min(rawMin[2], rawMax[2]);
  const zMax = Math.max(rawMin[2], rawMax[2]);
  const tableZ =
    typeof tableHeightM === "number" && Number.isFinite(tableHeightM)
      ? tableHeightM
      : 0.76;

  const leftPos = snapshot?.left_pos_m ?? [0.31, 0.16, tableZ + 0.1];
  const rightPos = snapshot?.right_pos_m ?? [0.31, -0.16, tableZ + 0.1];
  const headPos = snapshot?.head_pos_m ?? null;
  const wristMidX = 0.5 * (leftPos[0] + rightPos[0]);
  const wristMidZ = 0.5 * (leftPos[2] + rightPos[2]);
  const minClearanceMm = Math.round((Math.min(leftPos[2], rightPos[2]) - tableZ) * 1000);
  const sepMm =
    snapshot?.bimanual_wrist_sep_mm ??
    Math.round(
      Math.hypot(
        leftPos[0] - rightPos[0],
        leftPos[1] - rightPos[1],
        leftPos[2] - rightPos[2]
      ) * 1000
    );

  // Monochromatic Swiss Architectural Drafting Layout (760 x 164), Z spans [0.35, 1.48]m to cover Head Camera
  const sx = (x: number) => 24 + ((x + 0.04) / 0.86) * 326;
  const sz = (z: number) => 146 - ((z - 0.35) / 1.13) * 116;

  const tx = (x: number) => 410 + ((x + 0.04) / 0.86) * 326;
  const ty = (y: number) => 88 - (y / 0.7) * 56;

  const clampedTableLabelY = Math.max(42, Math.min(140, sz(tableZ) - 5));

  return (
    <div className="hero-card">
      <div className="hero-card-header">
        <span className="mono" style={{ fontSize: 11, letterSpacing: "0.06em", textTransform: "uppercase", color: "var(--text-muted)" }}>
          C1 Kinematic Safety Envelope · {snapshot ? `Live ${snapshot.node_id} Projection` : "Orthographic Projection"}
        </span>
        <span className="mono" style={{ fontSize: 11, color: "var(--text-muted)" }}>
          X [{xMin.toFixed(2)}, {xMax.toFixed(2)}] · Z_table {tableZ.toFixed(2)}m · Clearance {minClearanceMm >= 0 ? `+${minClearanceMm}` : minClearanceMm}mm
        </span>
      </div>

      <div className="hero-card-body" style={{ padding: "18px 24px" }}>
        <svg viewBox="0 0 760 162" style={{ width: "100%", height: "auto", display: "block" }}>
          <defs>
            <clipPath id="c1SideClip">
              <rect x="24" y="28" width="326" height="118" />
            </clipPath>
            <clipPath id="c1TopClip">
              <rect x="410" y="28" width="326" height="118" />
            </clipPath>
          </defs>

          {/* Left: Side Elevation (X-Z) */}
          <text x="24" y="16" fontSize="10" fill="var(--text-muted)" fontFamily="var(--font-mono)">
            FIG A. ELEVATION (X–Z · +X FORWARD, +Z UP)
          </text>
          <rect
            x="24"
            y="28"
            width="326"
            height="118"
            fill="none"
            stroke="var(--border-hairline)"
          />
          <g clipPath="url(#c1SideClip)">
            <rect
              x={sx(xMin)}
              y={sz(zMax)}
              width={Math.max(4, sx(xMax) - sx(xMin))}
              height={Math.max(4, sz(zMin) - sz(zMax))}
              fill="var(--bg-subtle)"
              stroke="var(--border-strong)"
              strokeWidth="1"
            />
            {/* Factory X=0.05m Datum */}
            <line
              x1={sx(0.05)}
              x2={sx(0.05)}
              y1="28"
              y2="146"
              stroke="var(--text-muted)"
              strokeWidth="1"
              strokeDasharray="2 3"
            />
            {/* Head link & optical gaze vector toward wrists */}
            {headPos && (
              <>
                <line
                  x1={sx(headPos[0])}
                  y1={sz(headPos[2])}
                  x2={sx(wristMidX)}
                  y2={sz(wristMidZ)}
                  stroke="var(--text-muted)"
                  strokeWidth="0.9"
                  strokeDasharray="2 3"
                  opacity="0.65"
                />
                <circle
                  cx={sx(headPos[0])}
                  cy={sz(headPos[2])}
                  r="2.6"
                  fill="var(--bg-surface)"
                  stroke="var(--text-primary)"
                  strokeWidth="1.3"
                />
                <text
                  x={sx(headPos[0]) + 7}
                  y={sz(headPos[2]) + 3}
                  fontSize="9"
                  fill="var(--text-muted)"
                  fontFamily="var(--font-mono)"
                >
                  HEAD ({headPos[2].toFixed(2)}m)
                </text>
              </>
            )}
            {/* Critical Tabletop Datum Z = 0.76m in signature terracotta */}
            <line
              x1={sx(0.22)}
              x2="350"
              y1={sz(tableZ)}
              y2={sz(tableZ)}
              stroke="var(--accent)"
              strokeWidth="1.5"
            />
            <text
              x="342"
              y={clampedTableLabelY}
              textAnchor="end"
              fontSize="9.5"
              fill="var(--accent)"
              fontFamily="var(--font-mono)"
            >
              TABLE Z = {tableZ.toFixed(2)}m
            </text>
            {/* Left & Right Wrist Markers */}
            <circle cx={sx(leftPos[0])} cy={sz(leftPos[2])} r="2.9" fill="var(--accent)" />
            <circle cx={sx(rightPos[0])} cy={sz(rightPos[2])} r="2.5" fill="var(--text-primary)" />
            <text
              x={Math.max(sx(leftPos[0]), sx(rightPos[0])) + 8}
              y={sz(wristMidZ) + 3}
              fontSize="9.5"
              fill="var(--text-secondary)"
              fontFamily="var(--font-mono)"
            >
              EEF ({wristMidX.toFixed(2)}m, {wristMidZ.toFixed(2)}m)
            </text>
          </g>

          {/* Right: Top-Down Plan (X-Y) */}
          <text x="410" y="16" fontSize="10" fill="var(--text-muted)" fontFamily="var(--font-mono)">
            FIG B. PLAN VIEW (X–Y · SEP {sepMm.toFixed(0)}mm ≥ 25mm)
          </text>
          <rect
            x="410"
            y="28"
            width="326"
            height="118"
            fill="none"
            stroke="var(--border-hairline)"
          />
          <g clipPath="url(#c1TopClip)">
            <rect
              x={tx(xMin)}
              y={ty(yMax)}
              width={Math.max(4, tx(xMax) - tx(xMin))}
              height={Math.max(4, ty(yMin) - ty(yMax))}
              fill="var(--bg-subtle)"
              stroke="var(--border-strong)"
              strokeWidth="1"
            />
            <line
              x1="410"
              x2="736"
              y1={ty(0)}
              y2={ty(0)}
              stroke="var(--border-hairline)"
              strokeDasharray="2 3"
            />
            <line
              x1={tx(leftPos[0])}
              y1={ty(leftPos[1])}
              x2={tx(rightPos[0])}
              y2={ty(rightPos[1])}
              stroke="var(--border-strong)"
              strokeDasharray="2 2"
            />
            <circle cx={tx(leftPos[0])} cy={ty(leftPos[1])} r="2.9" fill="var(--accent)" />
            <text x={tx(leftPos[0]) + 8} y={ty(leftPos[1]) + 3} fontSize="9.5" fill="var(--text-secondary)" fontFamily="var(--font-mono)">
              L ({(leftPos[0] * 1000).toFixed(0)}, {leftPos[1] >= 0 ? `+${(leftPos[1] * 1000).toFixed(0)}` : (leftPos[1] * 1000).toFixed(0)}mm)
            </text>
            <circle cx={tx(rightPos[0])} cy={ty(rightPos[1])} r="2.9" fill="var(--text-primary)" />
            <text x={tx(rightPos[0]) + 8} y={ty(rightPos[1]) + 3} fontSize="9.5" fill="var(--text-secondary)" fontFamily="var(--font-mono)">
              R ({(rightPos[0] * 1000).toFixed(0)}, {rightPos[1] >= 0 ? `+${(rightPos[1] * 1000).toFixed(0)}` : (rightPos[1] * 1000).toFixed(0)}mm)
            </text>
          </g>
        </svg>
      </div>
    </div>
  );
}
