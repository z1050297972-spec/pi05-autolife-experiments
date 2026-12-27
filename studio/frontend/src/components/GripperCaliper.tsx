import { useEffect, useMemo, useState } from "react";
import {
  mapGripperOpeningM,
  normalizeGripperKnots,
  type GripperKnot,
} from "../domain/roboticsMath";

interface Props {
  pikaMaxOpenM?: number;
  rawKnots?: unknown;
  liveOpenM?: number | null;
  focusOpenM?: number | null;
}

export function GripperCaliper({ pikaMaxOpenM = 0.0967, rawKnots, liveOpenM, focusOpenM }: Props) {
  const safePikaMaxM =
    typeof pikaMaxOpenM === "number" && Number.isFinite(pikaMaxOpenM) && pikaMaxOpenM > 0
      ? pikaMaxOpenM
      : 0.0967;

  const knots: readonly GripperKnot[] = useMemo(
    () => normalizeGripperKnots(rawKnots),
    [rawKnots]
  );

  const maxAutoM = knots[0][1];
  const upperPolicyM = Math.max(safePikaMaxM, maxAutoM);

  const [openM, setOpenM] = useState(
    typeof focusOpenM === "number" && Number.isFinite(focusOpenM) ? focusOpenM : 0.04835
  );

  useEffect(() => {
    if (typeof focusOpenM === "number" && Number.isFinite(focusOpenM)) {
      setOpenM(Math.max(0, Math.min(upperPolicyM, focusOpenM)));
    }
  }, [focusOpenM, upperPolicyM]);

  const mapped = useMemo(
    () => mapGripperOpeningM(openM, safePikaMaxM, knots),
    [openM, safePikaMaxM, knots]
  );

  const w = 360;
  const h = 154;
  const padL = 40;
  const padR = 16;
  const padT = 14;
  const padB = 26;
  const innerW = w - padL - padR;
  const innerH = h - padT - padB;

  const maxDeg = Math.max(1, knots[knots.length - 1][0]);
  const maxMm = Math.max(1, maxAutoM * 1000);
  const yTickMms = Array.from(
    new Set([0, Math.round(maxMm / 3), Math.round((2 * maxMm) / 3), Math.round(maxMm)])
  );

  const toX = (deg: number) => padL + (deg / maxDeg) * innerW;
  const toY = (mm: number) => padT + innerH - (mm / maxMm) * innerH;

  const polyPoints = knots
    .map(([deg, kOpenM]) => `${toX(deg).toFixed(1)},${toY(kOpenM * 1000).toFixed(1)}`)
    .join(" ");

  const curX = toX(mapped.motorDeg);
  const curY = toY(mapped.autolifeMm);
  const jawGapPx = 6 + mapped.c1Ratio01 * 94;

  const presets = useMemo(() => {
    const items: { id: string; label: string; val: number }[] = [
      { id: "closed", label: "0mm", val: 0 },
    ];
    if (typeof liveOpenM === "number" && Number.isFinite(liveOpenM) && liveOpenM > 0.001) {
      items.push({
        id: "live_310",
        label: `310实测 ${(liveOpenM * 1000).toFixed(1)}mm`,
        val: liveOpenM,
      });
    }
    items.push(
      { id: "mid", label: `${(safePikaMaxM * 500).toFixed(1)}mm`, val: safePikaMaxM * 0.5 },
      { id: "auto_max", label: `${(maxAutoM * 1000).toFixed(0)}mm`, val: maxAutoM }
    );
    if (safePikaMaxM > maxAutoM + 1e-4) {
      items.push({ id: "pika_max", label: `${(safePikaMaxM * 1000).toFixed(1)}mm`, val: safePikaMaxM });
    }
    return items;
  }, [safePikaMaxM, maxAutoM, liveOpenM]);

  return (
    <div className="equal-grid">
      <div className="insp-card" style={{ display: "flex", flexDirection: "column", gap: 14 }}>
        <div className="insp-heading" style={{ marginBottom: 0 }}>
          <span>1:1 Physical Caliper</span>
          <div style={{ display: "inline-flex", gap: 2 }}>
            {presets.map((p) => (
              <button
                key={p.id}
                className={`mini-pill mono ${Math.abs(openM - p.val) < 0.0008 ? "active" : ""}`}
                onClick={() => setOpenM(p.val)}
              >
                {p.label}
              </button>
            ))}
          </div>
        </div>

        <input
          type="range"
          className="editorial-range"
          min={0}
          max={upperPolicyM}
          step={0.0005}
          value={Math.min(upperPolicyM, openM)}
          onChange={(e) => setOpenM(Number(e.target.value))}
          style={{ width: "100%" }}
          aria-label="夹爪物理开合米数"
        />

        {/* Minimalist Architectural Jaw Gauge */}
        <div
          style={{
            height: 54,
            borderRadius: 7,
            border: "1px solid var(--border-hairline)",
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
          }}
        >
          <div style={{ width: 3, height: 28, background: "var(--text-primary)" }} />
          <div
            style={{
              width: jawGapPx,
              borderBottom: "1px dashed var(--text-muted)",
              textAlign: "center",
              fontSize: 10.5,
              color: "var(--text-secondary)",
              fontFamily: "var(--font-mono)",
              lineHeight: "18px",
            }}
          >
            {mapped.autolifeMm.toFixed(1)} mm
          </div>
          <div style={{ width: 3, height: 28, background: "var(--text-primary)" }} />
        </div>

        <div className="kv-list">
          <div className="kv-row">
            <span className="kv-key">Pika 示教物理开度</span>
            <span className="kv-val">{mapped.pikaMm.toFixed(2)} mm</span>
          </div>
          <div className="kv-row">
            <span className="kv-key">AutoLife 310 物理开度</span>
            <span className="kv-val">
              {mapped.autolifeMm.toFixed(2)} mm
              {mapped.saturated && (
                <span className="meta-chip amber" style={{ marginLeft: 6 }}>
                  饱和钳位
                </span>
              )}
            </span>
          </div>
          <div className="kv-row">
            <span className="kv-key">电机目标角 (4-Knot)</span>
            <span className="kv-val" style={{ color: "var(--accent)", fontWeight: 600 }}>
              {mapped.motorDeg.toFixed(1)}°
            </span>
          </div>
        </div>
      </div>

      <div className="insp-card">
        <div className="insp-heading">
          <span>4-Knot Motor Curve</span>
          <span className="mono" style={{ textTransform: "none" }}>
            C1 ratio {mapped.c1Ratio01.toFixed(3)}
          </span>
        </div>
        <svg viewBox={`0 0 ${w} ${h}`} style={{ width: "100%", height: "auto", display: "block" }}>
          {yTickMms.map((mm) => (
            <g key={mm}>
              <line
                x1={padL}
                x2={padL + innerW}
                y1={toY(mm)}
                y2={toY(mm)}
                stroke="var(--chart-grid)"
                strokeWidth="1"
              />
              <text
                x={padL - 8}
                y={toY(mm) + 3.5}
                textAnchor="end"
                fontSize="9.5"
                fill="var(--text-muted)"
                fontFamily="var(--font-mono)"
              >
                {mm}
              </text>
            </g>
          ))}

          {knots.map(([deg]) => (
            <text
              key={deg}
              x={toX(deg)}
              y={h - 6}
              textAnchor="middle"
              fontSize="9.5"
              fill="var(--text-muted)"
              fontFamily="var(--font-mono)"
            >
              {deg}°
            </text>
          ))}

          <polyline
            fill="none"
            stroke="var(--text-primary)"
            strokeWidth="1.5"
            points={polyPoints}
          />

          {knots.map(([deg, kOpenM], idx) => (
            <circle
              key={idx}
              cx={toX(deg)}
              cy={toY(kOpenM * 1000)}
              r="2.8"
              fill="var(--bg-surface)"
              stroke="var(--text-primary)"
              strokeWidth="1.4"
            />
          ))}

          <line
            x1={curX}
            x2={curX}
            y1={padT}
            y2={padT + innerH}
            stroke="var(--border-strong)"
            strokeDasharray="2 3"
            strokeWidth="1"
          />
          <circle
            cx={curX}
            cy={curY}
            r="4.2"
            fill="var(--accent)"
            stroke="var(--bg-surface)"
            strokeWidth="2"
          />
        </svg>
      </div>
    </div>
  );
}
