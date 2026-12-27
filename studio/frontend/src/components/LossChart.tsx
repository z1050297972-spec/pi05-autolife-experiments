import { useMemo, useRef, useState } from "react";
import type { TrainingPoint, TrainingRun } from "../types";

type MetricSeries = "loss" | "grad_norm" | "lr";

interface Props {
  points: TrainingPoint[];
  activeRunId?: string;
  otherRuns?: TrainingRun[];
}

export function LossChart({ points, activeRunId, otherRuns = [] }: Props) {
  const [series, setSeries] = useState<MetricSeries>("loss");
  const [compareId, setCompareId] = useState<string>("");
  const [hoverStep, setHoverStep] = useState<number | null>(null);
  const svgRef = useRef<SVGSVGElement>(null);

  const comparableRuns = useMemo(
    () => otherRuns.filter((r) => r.id !== activeRunId && r.points.length > 1),
    [otherRuns, activeRunId]
  );

  const compareRun = useMemo(
    () => comparableRuns.find((r) => r.id === compareId) || null,
    [comparableRuns, compareId]
  );

  const chart = useMemo(() => {
    const w = 780;
    const h = 220;
    const padL = 48;
    const padR = 16;
    const padT = 14;
    const padB = 26;
    const innerW = w - padL - padR;
    const innerH = h - padT - padB;

    if (!points.length) {
      return {
        w,
        h,
        padL,
        padT,
        innerW,
        innerH,
        path: "",
        area: "",
        emaPath: "",
        comparePath: "",
        compareNearest: (_s: number) => null as number | null,
        coords: [] as { x: number; y: number; val: number; point: TrainingPoint }[],
        yTicks: [] as { y: number; label: string }[],
        xTicks: [] as { x: number; label: string }[],
      };
    }

    const allPoints = compareRun ? [...points, ...compareRun.points] : points;
    const xs = allPoints.map((p) => p.step);
    const ys = allPoints.map((p) => p[series]);
    const rawMinX = Math.min(...xs);
    const rawMaxX = Math.max(...xs);
    const minX = rawMinX === rawMaxX ? Math.max(0, rawMinX - 1) : rawMinX;
    const maxX = rawMinX === rawMaxX ? rawMaxX + 1 : rawMaxX;
    const rawMaxY = Math.max(...ys);
    const maxY =
      series === "lr" ? Math.max(1e-7, rawMaxY * 1.1) : Math.max(0.05, rawMaxY * 1.08);
    const minY = 0;

    const toX = (x: number) => padL + ((x - minX) / (maxX - minX)) * innerW;
    const toY = (y: number) => padT + innerH - ((y - minY) / (maxY - minY)) * innerH;

    let ema = points[0][series];
    const emaYs = points.map((p, idx) => {
      const val = p[series];
      ema = idx === 0 ? val : 0.22 * val + 0.78 * ema;
      return ema;
    });

    const coords = points.map((p, i) => ({
      x: toX(p.step),
      y: toY(p[series]),
      emaY: toY(emaYs[i]),
      val: p[series],
      point: p,
    }));

    const path =
      coords.length === 1
        ? `M${padL.toFixed(1)},${coords[0].y.toFixed(1)} L${(padL + innerW).toFixed(1)},${coords[0].y.toFixed(1)}`
        : coords.map((c, i) => `${i === 0 ? "M" : "L"}${c.x.toFixed(1)},${c.y.toFixed(1)}`).join(" ");
    const emaPath =
      coords.length === 1
        ? path
        : coords.map((c, i) => `${i === 0 ? "M" : "L"}${c.x.toFixed(1)},${c.emaY.toFixed(1)}`).join(" ");
    const area =
      coords.length === 1
        ? `${path} L${(padL + innerW).toFixed(1)},${(padT + innerH).toFixed(1)} L${padL.toFixed(1)},${(padT + innerH).toFixed(1)} Z`
        : `${path} L${coords[coords.length - 1].x.toFixed(1)},${(padT + innerH).toFixed(1)} L${coords[0].x.toFixed(1)},${(padT + innerH).toFixed(1)} Z`;

    const comparePath = compareRun
      ? compareRun.points
          .map((p, i) => `${i === 0 ? "M" : "L"}${toX(p.step).toFixed(1)},${toY(p[series]).toFixed(1)}`)
          .join(" ")
      : "";

    const compareNearest = (targetStep: number) => {
      if (!compareRun) return null;
      let best: TrainingPoint | null = null;
      let bestD = Infinity;
      for (const pt of compareRun.points) {
        const d = Math.abs(pt.step - targetStep);
        if (d < bestD) {
          bestD = d;
          best = pt;
        }
      }
      return best ? best[series] : null;
    };

    const fmtY = (val: number) =>
      series === "lr" ? val.toExponential(1) : val >= 10 ? val.toFixed(1) : val.toFixed(2);

    const yTicks = [0, 0.33, 0.66, 1].map((r) => {
      const val = minY + r * (maxY - minY);
      return { y: toY(val), label: fmtY(val) };
    });

    const seenSteps = new Set<number>();
    const xTicks: { x: number; label: string }[] = [];
    for (const r of [0, 0.25, 0.5, 0.75, 1]) {
      const val = Math.round(minX + r * (maxX - minX));
      if (seenSteps.has(val)) continue;
      seenSteps.add(val);
      xTicks.push({
        x: toX(val),
        label: val >= 1000 ? `${(val / 1000).toFixed(1)}k` : String(val),
      });
    }

    return {
      w,
      h,
      padL,
      padT,
      innerW,
      innerH,
      path,
      area,
      emaPath,
      comparePath,
      compareNearest,
      coords,
      yTicks,
      xTicks,
    };
  }, [points, series, compareRun]);

  const handleMouseMove = (e: React.MouseEvent<SVGSVGElement>) => {
    if (!svgRef.current || chart.coords.length === 0) return;
    const rect = svgRef.current.getBoundingClientRect();
    const relX = ((e.clientX - rect.left) / rect.width) * chart.w;
    let bestStep = chart.coords[0].point.step;
    let bestDist = Infinity;
    for (const c of chart.coords) {
      const d = Math.abs(c.x - relX);
      if (d < bestDist) {
        bestDist = d;
        bestStep = c.point.step;
      }
    }
    setHoverStep(bestStep);
  };

  const activeCoord = useMemo(() => {
    if (!chart.coords.length) return null;
    if (hoverStep === null) return chart.coords[chart.coords.length - 1];
    let best = chart.coords[0];
    let bestD = Infinity;
    for (const c of chart.coords) {
      const d = Math.abs(c.point.step - hoverStep);
      if (d < bestD) {
        bestD = d;
        best = c;
      }
    }
    return best;
  }, [chart.coords, hoverStep]);

  const fmtVal = (v: number) => (series === "lr" ? v.toExponential(2) : v.toFixed(4));
  const cmpVal = activeCoord ? chart.compareNearest(activeCoord.point.step) : null;

  return (
    <div>
      <div
        style={{
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          gap: 12,
          marginBottom: 12,
          flexWrap: "wrap",
        }}
      >
        <div style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
          {(
            [
              ["loss", "Flow Loss"],
              ["grad_norm", "Grad Norm"],
              ["lr", "Learning Rate"],
            ] as [MetricSeries, string][]
          ).map(([id, label]) => (
            <button
              key={id}
              className={`mini-pill ${series === id ? "active" : ""}`}
              onClick={() => setSeries(id)}
            >
              {label}
            </button>
          ))}
        </div>

        <div style={{ display: "inline-flex", alignItems: "center", gap: 12 }}>
          {activeCoord && (
            <span className="mono" style={{ fontSize: 11.5, color: "var(--text-secondary)" }}>
              step {activeCoord.point.step.toLocaleString()} —{" "}
              <strong style={{ color: "var(--text-primary)" }}>{fmtVal(activeCoord.val)}</strong>
              {cmpVal !== null && (
                <span style={{ color: "var(--text-muted)" }}> · ref {fmtVal(cmpVal)}</span>
              )}
            </span>
          )}

          {comparableRuns.length > 0 && (
            <select
              className="chip-select mono"
              style={{ fontSize: 11.5 }}
              value={compareRun ? compareId : ""}
              onChange={(e) => setCompareId(e.target.value)}
            >
              <option value="">对比基线…</option>
              {comparableRuns.map((r) => (
                <option key={r.id} value={r.id}>
                  vs {r.id.replace(/^pi05_/, "")}
                </option>
              ))}
            </select>
          )}
        </div>
      </div>

      {points.length === 0 ? (
        <div className="empty-box">当前实验暂无采样曲线，请在上方切换其它实验记录</div>
      ) : (
        <svg
          ref={svgRef}
          viewBox={`0 0 ${chart.w} ${chart.h}`}
          style={{ width: "100%", height: "auto", display: "block", cursor: "crosshair" }}
          onMouseMove={handleMouseMove}
          onMouseLeave={() => setHoverStep(null)}
        >
          <defs>
            <linearGradient id="lossGrad" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#c96442" style={{ stopColor: "var(--accent)" }} stopOpacity="0.11" />
              <stop offset="100%" stopColor="#c96442" style={{ stopColor: "var(--accent)" }} stopOpacity="0.0" />
            </linearGradient>
          </defs>

          {chart.yTicks.map((t, idx) => (
            <g key={idx}>
              <line
                x1={chart.padL}
                x2={chart.padL + chart.innerW}
                y1={t.y}
                y2={t.y}
                stroke="var(--chart-grid)"
                strokeWidth="1"
              />
              <text
                x={chart.padL - 10}
                y={t.y + 3.5}
                textAnchor="end"
                fontSize="10"
                fill="var(--text-muted)"
                fontFamily="var(--font-mono)"
              >
                {t.label}
              </text>
            </g>
          ))}

          {chart.xTicks.map((t, idx) => (
            <text
              key={idx}
              x={t.x}
              y={chart.h - 6}
              textAnchor="middle"
              fontSize="10"
              fill="var(--text-muted)"
              fontFamily="var(--font-mono)"
            >
              {t.label}
            </text>
          ))}

          <path d={chart.area} fill="url(#lossGrad)" />

          {chart.comparePath && (
            <path
              d={chart.comparePath}
              fill="none"
              stroke="var(--text-muted)"
              strokeWidth="1.35"
              strokeDasharray="3 3"
              opacity="0.7"
            />
          )}

          <path
            d={chart.emaPath}
            fill="none"
            stroke="var(--accent)"
            strokeWidth="1.1"
            strokeDasharray="2 3"
            opacity="0.45"
          />

          <path
            d={chart.path}
            fill="none"
            stroke="var(--accent)"
            strokeWidth="1.85"
            strokeLinecap="round"
            strokeLinejoin="round"
          />

          {activeCoord && (
            <g>
              <line
                x1={activeCoord.x}
                x2={activeCoord.x}
                y1={chart.padT}
                y2={chart.padT + chart.innerH}
                stroke="var(--border-strong)"
                strokeWidth="1"
              />
              <circle
                cx={activeCoord.x}
                cy={activeCoord.y}
                r="3.8"
                fill="var(--accent)"
                stroke="var(--bg-surface)"
                strokeWidth="2"
              />
            </g>
          )}
        </svg>
      )}
    </div>
  );
}
